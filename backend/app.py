"""
CFM-WG Neural Network Weight Generation System - Backend Service
Refactored: Uses core/ module for algorithms, adds LLM-powered chat endpoint.

Version: 2.0.0
"""

import os
import sys
import json
import uuid
import shutil
import logging
import asyncio
import threading
import traceback
import pickle
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from datetime import datetime
from typing import Optional, List, Dict, Any
from enum import Enum

# FastAPI
from fastapi import FastAPI, HTTPException, UploadFile, File, BackgroundTasks, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

# Load .env
from dotenv import load_dotenv
load_dotenv(Path(__file__).parent / ".env")

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np

# Core modules (ported from flowmatching/)
from core.flow_matching import FlowMatching, WeightSpaceFlowModel
from core.models import (
    MLP_MNIST, MLP_Fashion_MNIST, MLP_Iris, ResNet20,
    MODEL_CLASSES, DATASET_CONFIGS, ARCHITECTURE_INFO
)
from core.utils import (
    evaluate_model as core_evaluate_model,
    get_data_loader, get_train_data_loader,
    recalibrate_bn_stats, count_parameters
)
from core.weight_space_objects import WeightSpaceObjectMLP, WeightSpaceObjectResnet

# LLM Service
from llm_service import SiliconFlowClient, ToolExecutor

# ─── Logging ───

log_handler = logging.FileHandler('cfm_wg_server.log')
log_handler.setLevel(logging.INFO)
log_handler.setFormatter(logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s'))

stream_handler = logging.StreamHandler()
stream_handler.setLevel(logging.INFO)
stream_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))

logging.basicConfig(level=logging.INFO, handlers=[log_handler, stream_handler])
logger = logging.getLogger(__name__)
logger.info("CFM-WG Backend v2.0 starting...")

# ─── Directory Configuration ───

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
MODEL_ZOO_DIR = DATA_DIR / "model_zoo"
CHECKPOINTS_DIR = DATA_DIR / "checkpoints"
GENERATED_DIR = DATA_DIR / "generated"
TEMP_DIR = DATA_DIR / "temp"

for dir_path in [MODEL_ZOO_DIR, CHECKPOINTS_DIR, GENERATED_DIR, TEMP_DIR]:
    dir_path.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
logger.info(f"Device: {DEVICE}")
if torch.cuda.is_available():
    logger.info(f"GPU: {torch.cuda.get_device_name(0)}")

# ─── Weight Utilities ───

def flatten_weights(model: nn.Module) -> torch.Tensor:
    return torch.cat([p.data.view(-1) for p in model.parameters()])

def unflatten_weights(flat_weights: torch.Tensor, model: nn.Module) -> None:
    idx = 0
    for p in model.parameters():
        numel = p.numel()
        p.data.copy_(flat_weights[idx:idx + numel].view(p.shape))
        idx += numel

# ─── Pydantic Models ───

class TaskStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"

class ModelZooInfo(BaseModel):
    id: str
    name: str
    architecture: str
    dataset: str
    num_models: int
    mean_accuracy: Optional[float] = None
    created_at: str
    is_aligned: bool = False

class TrainingConfig(BaseModel):
    model_zoo_id: str
    mode: str = "ot"
    n_iters: int = 30000
    hidden_dim: int = 512
    batch_size: int = 8
    learning_rate: float = 5e-4
    use_ot: bool = False

class GenerationConfig(BaseModel):
    checkpoint_id: str
    n_samples: int = 10
    n_steps: int = 50
    method: str = "euler"

class TaskInfo(BaseModel):
    task_id: str
    task_type: str
    status: TaskStatus
    progress: float = 0.0
    message: str = ""
    created_at: str
    completed_at: Optional[str] = None
    result: Optional[Dict[str, Any]] = None

class LoginRequest(BaseModel):
    username: str
    password: str

class RegisterRequest(BaseModel):
    username: str
    password: str
    confirm_password: str

class ChatRequest(BaseModel):
    message: str
    history: Optional[List[Dict]] = None

# ─── Manager Classes ───

class TaskManager:
    def __init__(self):
        self.tasks: Dict[str, TaskInfo] = {}

    def create_task(self, task_type: str) -> str:
        task_id = str(uuid.uuid4())[:8]
        self.tasks[task_id] = TaskInfo(
            task_id=task_id, task_type=task_type,
            status=TaskStatus.PENDING, message="Task created",
            created_at=datetime.now().isoformat()
        )
        return task_id

    def update_task(self, task_id: str, status=None, progress=None, message=None, result=None):
        if task_id not in self.tasks:
            return
        task = self.tasks[task_id]
        if status:
            task.status = TaskStatus(status) if isinstance(status, str) else status
        if progress is not None:
            task.progress = progress
        if message:
            task.message = message
        if result:
            task.result = result
        if task.status in [TaskStatus.COMPLETED, TaskStatus.FAILED]:
            task.completed_at = datetime.now().isoformat()

    def get_task(self, task_id: str) -> Optional[Dict]:
        t = self.tasks.get(task_id)
        if t:
            return t.dict()
        return None

    def list_tasks(self, limit: int = 20) -> List[TaskInfo]:
        return sorted(self.tasks.values(), key=lambda x: x.created_at, reverse=True)[:limit]

    def get_all_tasks(self) -> Dict[str, Dict]:
        """Return all tasks as plain dicts (for use by llm_service scanning by type/status)."""
        return {tid: t.dict() for tid, t in self.tasks.items()}


class ModelZooManager:
    def __init__(self, base_dir: Path):
        self.base_dir = base_dir
        self.metadata_file = base_dir / "metadata.json"
        self.model_zoos: Dict[str, ModelZooInfo] = {}
        self._load_metadata()

    def _load_metadata(self):
        if self.metadata_file.exists():
            try:
                with open(self.metadata_file, 'r') as f:
                    data = json.load(f)
                    for zoo_id, zoo_data in data.items():
                        self.model_zoos[zoo_id] = ModelZooInfo(**zoo_data)
            except Exception as e:
                logger.error(f"Failed to load zoo metadata: {e}")

    def _save_metadata(self):
        data = {k: v.dict() for k, v in self.model_zoos.items()}
        with open(self.metadata_file, 'w') as f:
            json.dump(data, f, indent=2)

    def create_model_zoo(self, name: str, architecture: str, dataset: str) -> dict:
        zoo_id = str(uuid.uuid4())[:8]
        (self.base_dir / zoo_id).mkdir(parents=True, exist_ok=True)
        self.model_zoos[zoo_id] = ModelZooInfo(
            id=zoo_id, name=name, architecture=architecture, dataset=dataset,
            num_models=0, created_at=datetime.now().isoformat()
        )
        self._save_metadata()
        return {"id": zoo_id, "name": name}

    def get_model_zoo(self, zoo_id: str) -> Optional[dict]:
        z = self.model_zoos.get(zoo_id)
        if not z:
            return None
        # Always count real .pt files on disk so UI reflects actual state
        zoo_dir = self.base_dir / zoo_id
        real_count = len(list(zoo_dir.glob("*.pt"))) if zoo_dir.exists() else 0
        if real_count != z.num_models:
            z.num_models = real_count
            self._save_metadata()
        return z.dict()

    def list_model_zoos(self) -> List[dict]:
        result = []
        changed = False
        for zoo_id, z in self.model_zoos.items():
            zoo_dir = self.base_dir / zoo_id
            real_count = len(list(zoo_dir.glob("*.pt"))) if zoo_dir.exists() else 0
            if real_count != z.num_models:
                z.num_models = real_count
                changed = True
            result.append(z.dict())
        if changed:
            self._save_metadata()
        return result

    def delete_model_zoo(self, zoo_id: str) -> bool:
        if zoo_id not in self.model_zoos:
            return False
        shutil.rmtree(self.base_dir / zoo_id, ignore_errors=True)
        del self.model_zoos[zoo_id]
        self._save_metadata()
        return True

    def add_model(self, zoo_id: str, model_file: UploadFile, accuracy: float = None) -> str:
        if zoo_id not in self.model_zoos:
            raise ValueError(f"Model Zoo not found: {zoo_id}")
        zoo = self.model_zoos[zoo_id]
        model_path = self.base_dir / zoo_id / f"model_{zoo.num_models:04d}.pt"
        with open(model_path, 'wb') as f:
            f.write(model_file.file.read())
        zoo.num_models += 1
        if accuracy is not None:
            if zoo.mean_accuracy is None:
                zoo.mean_accuracy = accuracy
            else:
                zoo.mean_accuracy = (zoo.mean_accuracy * (zoo.num_models - 1) + accuracy) / zoo.num_models
        self._save_metadata()
        return model_path.name

    def load_weights(self, zoo_id: str, max_models: int = None) -> List[torch.Tensor]:
        if zoo_id not in self.model_zoos:
            return []
        zoo = self.model_zoos[zoo_id]
        zoo_dir = self.base_dir / zoo_id
        model_files = sorted(zoo_dir.glob("*.pt"))
        if max_models:
            model_files = model_files[:max_models]
        weights = []
        model_class = MODEL_CLASSES.get(zoo.architecture)
        for f in model_files:
            try:
                state_dict = torch.load(f, map_location='cpu')
                if callable(model_class):
                    model = model_class() if zoo.architecture.startswith("resnet") else model_class()
                else:
                    model = model_class()
                model.load_state_dict(state_dict)
                weights.append(flatten_weights(model))
            except Exception as e:
                logger.warning(f"Failed to load {f}: {e}")
        return weights


class CheckpointManager:
    def __init__(self, base_dir: Path):
        self.base_dir = base_dir
        self.metadata_file = base_dir / "checkpoints.json"
        self.checkpoints: Dict[str, Dict] = {}
        self._load_metadata()

    def _load_metadata(self):
        if self.metadata_file.exists():
            try:
                with open(self.metadata_file, 'r') as f:
                    self.checkpoints = json.load(f)
            except Exception as e:
                logger.error(f"Failed to load checkpoint metadata: {e}")

    def _save_metadata(self):
        with open(self.metadata_file, 'w') as f:
            json.dump(self.checkpoints, f, indent=2)

    def load_checkpoint(self, checkpoint_id: str) -> Optional[dict]:
        path = self.base_dir / f"{checkpoint_id}.pt"
        if not path.exists():
            return None
        return torch.load(path, map_location='cpu')

    def list_checkpoints(self) -> List[dict]:
        return list(self.checkpoints.values())

    def delete_checkpoint(self, checkpoint_id: str) -> bool:
        if checkpoint_id not in self.checkpoints:
            return False
        (self.base_dir / f"{checkpoint_id}.pt").unlink(missing_ok=True)
        del self.checkpoints[checkpoint_id]
        self._save_metadata()
        return True

    def rename_checkpoint(self, checkpoint_id: str, display_name: str) -> bool:
        if checkpoint_id not in self.checkpoints:
            return False
        self.checkpoints[checkpoint_id]["display_name"] = display_name
        self._save_metadata()
        return True

    def get_checkpoint_path(self, checkpoint_id: str) -> Optional[Path]:
        path = self.base_dir / f"{checkpoint_id}.pt"
        return path if path.exists() else None


# ─── Global Managers ───

task_manager = TaskManager()
model_zoo_manager = ModelZooManager(MODEL_ZOO_DIR)
checkpoint_manager = CheckpointManager(CHECKPOINTS_DIR)
executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="cfm_worker")

# LLM client
llm_client = SiliconFlowClient()
tool_executor = ToolExecutor({
    "zoo_manager": model_zoo_manager,
    "checkpoint_manager": checkpoint_manager,
    "task_manager": task_manager,
})

# ─── FastAPI Application ───

app = FastAPI(
    title="CFM-WG 神经网络权重生成系统",
    description="基于条件流匹配的神经网络权重生成 + AI 助手",
    version="2.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# =============================================================================
# API Routes - System
# =============================================================================

@app.get("/", tags=["System"])
async def root():
    return {"name": "CFM-WG 神经网络权重生成系统", "version": "2.0.0", "status": "running"}

@app.get("/api/health", tags=["System"])
async def health_check():
    return {
        "status": "healthy",
        "cuda_available": torch.cuda.is_available(),
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "device": str(DEVICE)
    }

@app.get("/api/architectures", tags=["System"])
async def get_architectures():
    return {"architectures": ARCHITECTURE_INFO}


# =============================================================================
# API Routes - Authentication
# =============================================================================

USERS_DB = {
    "admin": {"password": "admin", "role": "admin", "display_name": "管理员"},
    "user": {"password": "user123", "role": "user", "display_name": "普通用户"},
}

@app.post("/api/login", tags=["Auth"])
async def login(request: LoginRequest):
    user = USERS_DB.get(request.username)
    if not user or user["password"] != request.password:
        return JSONResponse(status_code=200, content={"success": False, "message": "用户名或密码错误"})
    token = str(uuid.uuid4())
    return {
        "success": True, "username": request.username,
        "role": user["role"], "display_name": user["display_name"],
        "token": token, "message": "登录成功"
    }

@app.post("/api/register", tags=["Auth"])
async def register(request: RegisterRequest):
    if request.username in USERS_DB:
        return JSONResponse(status_code=200, content={"success": False, "message": "用户名已存在"})
    if len(request.username.strip()) < 2:
        return JSONResponse(status_code=200, content={"success": False, "message": "用户名至少2个字符"})
    if len(request.password) < 4:
        return JSONResponse(status_code=200, content={"success": False, "message": "密码至少4个字符"})
    if request.password != request.confirm_password:
        return JSONResponse(status_code=200, content={"success": False, "message": "两次密码不一致"})
    USERS_DB[request.username] = {
        "password": request.password,
        "role": "user",
        "display_name": request.username,
    }
    logger.info(f"New user registered: {request.username}")
    return {"success": True, "message": "注册成功，请登录"}


# =============================================================================
# API Routes - Model Zoo
# =============================================================================

@app.get("/api/model-zoo", tags=["Model Zoo"])
async def list_model_zoos():
    zoos = model_zoo_manager.list_model_zoos()
    return {"total": len(zoos), "model_zoos": zoos}

@app.post("/api/model-zoo", tags=["Model Zoo"])
async def create_model_zoo(name: str = Query(...), architecture: str = Query(...),
                           dataset: str = Query(...)):
    if architecture not in MODEL_CLASSES:
        raise HTTPException(400, f"Unsupported architecture: {architecture}")
    result = model_zoo_manager.create_model_zoo(name, architecture, dataset)
    return {"message": "Model Zoo created", "zoo_id": result["id"]}

@app.get("/api/model-zoo/{zoo_id}", tags=["Model Zoo"])
async def get_model_zoo(zoo_id: str):
    zoo = model_zoo_manager.get_model_zoo(zoo_id)
    if not zoo:
        raise HTTPException(404, "Model Zoo not found")
    return {"info": zoo}

@app.post("/api/model-zoo/{zoo_id}/upload", tags=["Model Zoo"])
async def upload_model(zoo_id: str, file: UploadFile = File(...),
                       accuracy: Optional[float] = Query(None)):
    zoo = model_zoo_manager.get_model_zoo(zoo_id)
    if not zoo:
        raise HTTPException(404, "Model Zoo not found")
    if not file.filename.endswith(('.pt', '.pth')):
        raise HTTPException(400, "Only .pt or .pth files allowed")
    filename = model_zoo_manager.add_model(zoo_id, file, accuracy)
    return {"message": "Model uploaded", "filename": filename}

@app.delete("/api/model-zoo/{zoo_id}", tags=["Model Zoo"])
async def delete_model_zoo(zoo_id: str):
    if not model_zoo_manager.delete_model_zoo(zoo_id):
        raise HTTPException(404, "Model Zoo not found")
    return {"message": "Model Zoo deleted"}


# =============================================================================
# API Routes - Training (uses core FlowMatching class)
# =============================================================================

@app.post("/api/train", tags=["Training"])
async def start_training(config: TrainingConfig):
    zoo = model_zoo_manager.get_model_zoo(config.model_zoo_id)
    if not zoo:
        raise HTTPException(404, "Model Zoo not found")
    # Count real model files on disk (metadata may be stale from background generation)
    from pathlib import Path as _P
    real_files = list((_P(model_zoo_manager.base_dir) / config.model_zoo_id).glob("*.pt"))
    if len(real_files) < 3:
        raise HTTPException(400, f"Need at least 3 models, got {len(real_files)} (generation may still be running)")
    task_id = task_manager.create_task("training")
    executor.submit(run_training_task, task_id, config.dict(), zoo)
    return {"message": "Training task created", "task_id": task_id}


def run_training_task(task_id: str, config: dict, zoo: dict):
    """Training using the reference FlowMatching class with PCA."""
    try:
        logger.info(f"=== Training task {task_id} started ===")
        task_manager.update_task(task_id, status=TaskStatus.RUNNING, message="Loading weights...")

        # Load weights
        weights = model_zoo_manager.load_weights(zoo["id"])
        if len(weights) < 3:
            raise ValueError(f"Not enough valid weights: {len(weights)}")

        weights_tensor = torch.stack(weights).to(DEVICE)
        flat_dim = weights_tensor.shape[1]
        logger.info(f"Loaded {len(weights)} models, dim={flat_dim:,}")

        task_manager.update_task(task_id, progress=5,
                                 message=f"Loaded {len(weights)} models, dim={flat_dim:,}")

        # Git Re-Basin alignment (optional, fail-safe)
        try:
            from core.permutation_specs import get_permutation_spec
            from core.gitrebasin import weight_matching, apply_permutation

            perm_spec = get_permutation_spec(zoo["architecture"])
            model_class = MODEL_CLASSES[zoo["architecture"]]
            ref_model = model_class() if zoo["architecture"].startswith("resnet") else model_class()
            unflatten_weights(weights[0], ref_model)
            ref_params = {k: v.detach().clone() for k, v in ref_model.named_parameters()}

            aligned_weights = [weights[0]]
            for i in range(1, len(weights)):
                m = model_class() if zoo["architecture"].startswith("resnet") else model_class()
                unflatten_weights(weights[i], m)
                params = {k: v.detach().clone() for k, v in m.named_parameters()}
                perm = weight_matching(perm_spec, ref_params, params,
                                        max_iter=100, silent=True, device=DEVICE)
                aligned_params = apply_permutation(perm_spec, perm, params)
                am = model_class() if zoo["architecture"].startswith("resnet") else model_class()
                for name, param in am.named_parameters():
                    param.data.copy_(aligned_params[name])
                aligned_weights.append(flatten_weights(am))
                if (i + 1) % 10 == 0:
                    task_manager.update_task(task_id, progress=5 + (i / len(weights)) * 5,
                                             message=f"Aligning {i + 1}/{len(weights)}...")

            weights_tensor = torch.stack(aligned_weights).to(DEVICE)
            logger.info("Git Re-Basin alignment completed")
        except Exception as e:
            logger.warning(f"Alignment skipped: {e}")

        task_manager.update_task(task_id, progress=10, message="Preparing training data...")

        # PCA dimensionality reduction — always apply, matching reference (99 components)
        from sklearn.decomposition import IncrementalPCA
        n_models = weights_tensor.shape[0]
        pca_comp = min(99, n_models - 1, flat_dim)
        ipca = IncrementalPCA(n_components=pca_comp,
                              batch_size=max(pca_comp + 1, 10))
        latent = ipca.fit_transform(weights_tensor.cpu().numpy())
        target_tensor = torch.tensor(latent, dtype=torch.float32)
        actual_dim = target_tensor.shape[1]
        logger.info(f"PCA: {flat_dim:,} → {actual_dim} components (explained var: "
                    f"{ipca.explained_variance_ratio_.sum():.2%})")
        task_manager.update_task(task_id, progress=12,
                                 message=f"PCA: {flat_dim:,} → {actual_dim} dims")

        # Source distribution: fixed std=0.01 as per reference (NOT computed from target)
        SOURCE_STD = 0.01
        source_tensor = torch.randn_like(target_tensor) * SOURCE_STD
        logger.info(f"Source std: {SOURCE_STD} (fixed), Target std: {target_tensor.std().item():.6f}")

        # batch_size=8 as per reference; ensure we have enough samples
        batch_size = min(config.get('batch_size', 8), len(weights))
        batch_size = max(batch_size, 2)  # need at least 2 for drop_last
        sourceloader = DataLoader(TensorDataset(source_tensor),
                                  batch_size=batch_size, shuffle=True, drop_last=True)
        targetloader = DataLoader(TensorDataset(target_tensor),
                                  batch_size=batch_size, shuffle=True, drop_last=True)

        # Build flow model
        hidden_dim = config['hidden_dim']
        flow_model = WeightSpaceFlowModel(actual_dim, hidden_dim).to(DEVICE)
        cfm = FlowMatching(
            sourceloader=sourceloader, targetloader=targetloader,
            model=flow_model, mode="velocity", t_dist="uniform", device=DEVICE
        )
        cfm.input_dim = actual_dim

        # Progress callback
        def on_progress(step, total, loss):
            pct = 15 + int(step / total * 80)
            task_manager.update_task(task_id, progress=pct,
                                     message=f"Training: {step}/{total}, loss={loss:.6f}")
            if step % 100 == 0 or step == total:
                logger.info(f"[Training] task={task_id} step={step}/{total} loss={loss:.6f} pct={pct}%")
        cfm.set_progress_callback(on_progress)

        n_iters = config['n_iters']
        optimizer = optim.AdamW(flow_model.parameters(), lr=config['learning_rate'],
                                 weight_decay=1e-5, betas=(0.9, 0.95))
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_iters, eta_min=1e-6)

        task_manager.update_task(task_id, progress=15, message="Training flow model...")

        cfm.train(n_iters=n_iters, optimizer=optimizer, scheduler=scheduler,
                  sigma=0.001, patience=100, log_freq=50)

        # Save checkpoint
        checkpoint_id = f"ckpt_{task_id}"
        ckpt_data = {
            "model_state_dict": flow_model.state_dict(),
            "best_loss": cfm.best_loss,
            "config": {
                "zoo_id": zoo["id"], "architecture": zoo["architecture"],
                "actual_dim": actual_dim, "hidden_dim": hidden_dim,
                "flat_dim": flat_dim, "n_iters": n_iters,
                "source_std": SOURCE_STD  # fixed 0.01 matching reference
            }
        }
        if cfm.best_model_state:
            ckpt_data["best_model_state"] = cfm.best_model_state
        if ipca is not None:
            ckpt_data["pca"] = pickle.dumps(ipca)

        torch.save(ckpt_data, str(CHECKPOINTS_DIR / f"{checkpoint_id}.pt"))

        checkpoint_manager.checkpoints[checkpoint_id] = {
            "id": checkpoint_id,
            "config": ckpt_data["config"],
            "metrics": {"best_loss": cfm.best_loss, "total_iters": n_iters},
            "created_at": datetime.now().isoformat(),
        }
        checkpoint_manager._save_metadata()

        task_manager.update_task(
            task_id, status=TaskStatus.COMPLETED, progress=100,
            message=f"Training completed! Best loss: {cfm.best_loss:.6f}",
            result={"checkpoint_id": checkpoint_id, "best_loss": cfm.best_loss, "weight_dim": flat_dim}
        )

    except Exception as e:
        logger.error(f"Training failed: {e}\n{traceback.format_exc()}")
        task_manager.update_task(task_id, status=TaskStatus.FAILED,
                                 message=f"Training failed: {str(e)}")


# =============================================================================
# API Routes - Generation (uses core FlowMatching class)
# =============================================================================

@app.post("/api/generate", tags=["Generation"])
async def start_generation(config: GenerationConfig):
    if config.checkpoint_id not in checkpoint_manager.checkpoints:
        raise HTTPException(404, "Checkpoint not found")
    task_id = task_manager.create_task("generation")
    executor.submit(run_generation_task, task_id, config.dict())
    return {"message": "Generation task created", "task_id": task_id}


def run_generation_task(task_id: str, config: dict):
    """Generate models using the reference FlowMatching pipeline."""
    try:
        logger.info(f"=== Generation task {task_id} started ===")
        task_manager.update_task(task_id, status=TaskStatus.RUNNING, message="Loading checkpoint...")

        ckpt = checkpoint_manager.load_checkpoint(config['checkpoint_id'])
        if not ckpt:
            raise ValueError("Failed to load checkpoint")

        ckpt_config = ckpt["config"]
        actual_dim = ckpt_config["actual_dim"]
        hidden_dim = ckpt_config["hidden_dim"]
        source_std = ckpt_config["source_std"]
        architecture = ckpt_config["architecture"]
        flat_dim = ckpt_config["flat_dim"]

        # Restore PCA
        ipca = None
        if "pca" in ckpt:
            ipca = pickle.loads(ckpt["pca"])

        # Build flow model
        flow_model = WeightSpaceFlowModel(actual_dim, hidden_dim).to(DEVICE)
        best_state = ckpt.get("best_model_state", ckpt["model_state_dict"])
        flow_model.load_state_dict(best_state)
        flow_model.eval()

        n_samples = config['n_samples']
        task_manager.update_task(task_id, progress=10, message=f"Generating {n_samples} models...")

        # Use source_std from checkpoint (should be 0.01), fallback to 0.01
        gen_source_std = float(ckpt_config.get('source_std', 0.01))
        logger.info(f"[Generation] using source_std={gen_source_std}, actual_dim={actual_dim}")

        # Generate with 100-step RK4 as per reference
        with torch.no_grad():
            random_flat = torch.randn(n_samples, actual_dim, device=DEVICE) * gen_source_std
            cfm = FlowMatching(
                sourceloader=None, targetloader=None,
                model=flow_model, mode="velocity", device=DEVICE
            )
            cfm.best_model_state = best_state
            # n_steps=100, method=rk4 matching reference integration_steps/method
            n_steps = config.get('n_steps', 100)
            method = config.get('method', 'rk4')
            generated_flat = cfm.map(random_flat, n_steps=n_steps, method=method)

        # Inverse PCA
        if ipca is not None:
            generated_flat = ipca.inverse_transform(generated_flat.cpu().numpy())
            generated_flat = torch.tensor(generated_flat, dtype=torch.float32, device=DEVICE)

        task_manager.update_task(task_id, progress=50, message="Reconstructing models...")

        # Save generated weights
        gen_dir = GENERATED_DIR / task_id
        gen_dir.mkdir(parents=True, exist_ok=True)
        model_class = MODEL_CLASSES[architecture]
        generated_files = []

        for i in range(n_samples):
            if callable(model_class):
                model = model_class() if architecture.startswith("resnet") else model_class()
            else:
                model = model_class()
            unflatten_weights(generated_flat[i].cpu(), model)

            # BN recalibration for ResNets
            ds_config = DATASET_CONFIGS.get(architecture, {})
            if "resnet" in architecture:
                model = recalibrate_bn_stats(model, 'cpu', dataset=ds_config.get('dataset', 'cifar10'))

            save_path = gen_dir / f"generated_{i:04d}.pt"
            torch.save(model.state_dict(), save_path)
            generated_files.append(str(save_path))

            progress = 50 + (i + 1) / n_samples * 40
            task_manager.update_task(task_id, progress=progress,
                                     message=f"Saved {i + 1}/{n_samples} models")
            logger.info(f"[Generation] task={task_id} saved {i + 1}/{n_samples} models ({progress:.0f}%)")

        task_manager.update_task(
            task_id, status=TaskStatus.COMPLETED, progress=100,
            message="Generation completed",
            result={
                "n_samples": n_samples, "n_steps": config['n_steps'],
                "generated_files": generated_files, "output_dir": str(gen_dir),
                "architecture": architecture,
                "dataset": DATASET_CONFIGS.get(architecture, {}).get("dataset", "unknown"),
                "checkpoint_id": config['checkpoint_id']
            }
        )

    except Exception as e:
        logger.error(f"Generation failed: {e}\n{traceback.format_exc()}")
        task_manager.update_task(task_id, status=TaskStatus.FAILED,
                                 message=f"Generation failed: {str(e)}")


# =============================================================================
# API Routes - Generated Models (List & Download)
# =============================================================================

@app.get("/api/generated", tags=["Generated Models"])
async def list_generated_tasks():
    tasks = task_manager.list_tasks(limit=100)
    generation_tasks = [
        t.dict() for t in tasks
        if t.task_type == "generation" and t.status == TaskStatus.COMPLETED
    ]
    return {"total": len(generation_tasks), "tasks": generation_tasks}

@app.get("/api/generated/{task_id}", tags=["Generated Models"])
async def get_generated_models(task_id: str):
    task = task_manager.get_task(task_id)
    if not task:
        raise HTTPException(404, "Task not found")
    result = task.get("result") or {}
    generated_files = result.get('generated_files', [])
    models = []
    for i, fp in enumerate(generated_files):
        path = Path(fp)
        if path.exists():
            models.append({"index": i, "filename": path.name, "size": path.stat().st_size})
    return {
        "task_id": task_id, "architecture": result.get('architecture', 'unknown'),
        "dataset": result.get('dataset', 'unknown'),
        "n_samples": result.get('n_samples', 0), "models": models,
    }

@app.get("/api/generated/{task_id}/download/{model_index}", tags=["Generated Models"])
async def download_generated_model(task_id: str, model_index: int):
    task = task_manager.get_task(task_id)
    if not task:
        raise HTTPException(404, "Task not found")
    result = task.get("result") or {}
    generated_files = result.get('generated_files', [])
    if model_index < 0 or model_index >= len(generated_files):
        raise HTTPException(404, "Model index not found")
    fp = Path(generated_files[model_index])
    if not fp.exists():
        raise HTTPException(404, "File not found")
    return FileResponse(path=str(fp), filename=f"gen_model_{task_id}_{model_index:04d}.pt",
                         media_type="application/octet-stream")

@app.get("/api/generated/{task_id}/download-all", tags=["Generated Models"])
async def download_all_generated_models(task_id: str):
    import zipfile
    task = task_manager.get_task(task_id)
    if not task:
        raise HTTPException(404, "Task not found")
    result = task.get("result") or {}
    generated_files = result.get('generated_files', [])
    if not generated_files:
        raise HTTPException(404, "No generated files found")
    zip_path = TEMP_DIR / f"generated_{task_id}.zip"
    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
        for i, fp in enumerate(generated_files):
            p = Path(fp)
            if p.exists():
                zipf.write(p, f"generated_{i:04d}.pt")
    return FileResponse(path=str(zip_path), filename=f"cfm_wg_generated_{task_id}.zip",
                         media_type="application/zip")


# =============================================================================
# API Routes - Evaluation (uses core evaluate_model)
# =============================================================================

@app.post("/api/evaluate", tags=["Evaluation"])
async def evaluate_generated(task_id: str = Query(..., description="Generation task ID")):
    gen_task = task_manager.get_task(task_id)
    if not gen_task or gen_task.get("task_type") != "generation":
        raise HTTPException(404, "Generation task not found")
    if gen_task.get("status") != TaskStatus.COMPLETED:
        raise HTTPException(400, "Generation task not completed")
    eval_task_id = task_manager.create_task("evaluation")
    executor.submit(run_evaluation_task, eval_task_id, gen_task.get("result", {}))
    return {"message": "Evaluation task created", "task_id": eval_task_id}


def run_evaluation_task(task_id: str, gen_result: dict):
    try:
        task_manager.update_task(task_id, status=TaskStatus.RUNNING, message="Evaluating...")
        generated_files = gen_result.get('generated_files', [])
        architecture = gen_result.get('architecture', 'mlp_mnist')
        ds_config = DATASET_CONFIGS.get(architecture, {})
        dataset_name = ds_config.get("dataset", "mnist")

        model_class = MODEL_CLASSES.get(architecture, MLP_MNIST)
        test_loader = get_data_loader(dataset_name, batch_size=256)

        accuracies = []
        for i, fp in enumerate(generated_files):
            if callable(model_class):
                model = model_class() if architecture.startswith("resnet") else model_class()
            else:
                model = model_class()
            model = model.to(DEVICE)
            model.load_state_dict(torch.load(fp, map_location=DEVICE))
            acc = core_evaluate_model(model, test_loader, DEVICE)
            accuracies.append(acc)
            progress = (i + 1) / len(generated_files) * 90
            task_manager.update_task(task_id, progress=progress,
                                     message=f"Model {i + 1}/{len(generated_files)}: {acc:.2f}%")

        mean_acc = np.mean(accuracies)
        std_acc = np.std(accuracies)
        task_manager.update_task(
            task_id, status=TaskStatus.COMPLETED, progress=100,
            message=f"Evaluation done: {mean_acc:.2f}% ± {std_acc:.2f}%",
            result={
                "num_models": len(accuracies),
                "mean_accuracy": round(float(mean_acc), 2),
                "std_accuracy": round(float(std_acc), 2),
                "accuracies": [round(a, 2) for a in accuracies]
            }
        )
    except Exception as e:
        logger.error(f"Evaluation failed: {e}\n{traceback.format_exc()}")
        task_manager.update_task(task_id, status=TaskStatus.FAILED,
                                 message=f"Evaluation failed: {str(e)}")


# =============================================================================
# API Routes - Tasks
# =============================================================================

@app.get("/api/tasks", tags=["Tasks"])
async def list_tasks(limit: int = Query(20)):
    tasks = task_manager.list_tasks(limit)
    return {"total": len(tasks), "tasks": [t.dict() for t in tasks]}

@app.get("/api/tasks/{task_id}", tags=["Tasks"])
async def get_task(task_id: str):
    task = task_manager.get_task(task_id)
    if not task:
        raise HTTPException(404, "Task not found")
    return task


# =============================================================================
# API Routes - Checkpoints
# =============================================================================

@app.get("/api/checkpoints", tags=["Checkpoints"])
async def list_checkpoints():
    ckpts = checkpoint_manager.list_checkpoints()
    return {"total": len(ckpts), "checkpoints": ckpts}

@app.delete("/api/checkpoints/{checkpoint_id}", tags=["Checkpoints"])
async def delete_checkpoint(checkpoint_id: str):
    if not checkpoint_manager.delete_checkpoint(checkpoint_id):
        raise HTTPException(404, "Checkpoint not found")
    return {"message": "Checkpoint deleted"}


@app.patch("/api/checkpoints/{checkpoint_id}", tags=["Checkpoints"])
async def rename_checkpoint(checkpoint_id: str, body: dict):
    """Rename a checkpoint (update display_name)."""
    display_name = body.get("display_name", "").strip()
    if not display_name:
        raise HTTPException(400, "display_name is required")
    if not checkpoint_manager.rename_checkpoint(checkpoint_id, display_name):
        raise HTTPException(404, "Checkpoint not found")
    return {"message": "Checkpoint renamed", "checkpoint_id": checkpoint_id, "display_name": display_name}


@app.get("/api/checkpoints/{checkpoint_id}/download", tags=["Checkpoints"])
async def download_checkpoint(checkpoint_id: str):
    """Download a checkpoint .pt file."""
    path = checkpoint_manager.get_checkpoint_path(checkpoint_id)
    if path is None:
        raise HTTPException(404, "Checkpoint file not found")
    from fastapi.responses import FileResponse
    return FileResponse(
        path=str(path),
        media_type="application/octet-stream",
        filename=f"{checkpoint_id}.pt",
    )



# =============================================================================
# API Routes - LLM Chat (SSE Streaming)
# =============================================================================

@app.post("/api/llm/chat", tags=["LLM"])
async def llm_chat(request: ChatRequest):
    """Stream LLM responses via Server-Sent Events."""

    messages = request.history or []
    messages.append({"role": "user", "content": request.message})

    async def event_stream():
        try:
            async for chunk in llm_client.chat_with_tools(
                messages, tool_executor.execute, max_rounds=15
            ):
                yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
        except Exception as e:
            yield f"data: {json.dumps({'type': 'error', 'content': str(e)}, ensure_ascii=False)}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        }
    )


@app.get("/api/llm/tasks/{task_id}", tags=["LLM"])
async def get_llm_task(task_id: str):
    """Get status of a task initiated by LLM."""
    task = task_manager.get_task(task_id)
    if not task:
        raise HTTPException(404, "Task not found")
    return task


# =============================================================================
# Main
# =============================================================================

if __name__ == "__main__":
    import uvicorn

    print("=" * 60)
    print("CFM-WG 神经网络权重生成系统 v2.0")
    print(f"Device: {DEVICE}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    else:
        print("GPU: None (CPU mode)")
    print("=" * 60)

    uvicorn.run(app, host="0.0.0.0", port=8091, log_level="info")
