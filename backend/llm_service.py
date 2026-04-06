"""
SiliconFlow LLM Integration Service
Uses the OpenAI-compatible API with Kimi-K2.5 model.
Supports streaming, tool calling, and web search.
"""

import os
import json
import asyncio
import logging
import subprocess
import sys
import traceback
from typing import AsyncGenerator, Dict, List, Optional, Any
from pathlib import Path

import httpx

logger = logging.getLogger(__name__)

# ─── Configuration ───

SILICONFLOW_BASE_URL = os.getenv("SILICONFLOW_BASE_URL", "https://api.siliconflow.cn/v1")
SILICONFLOW_API_KEY = os.getenv("SILICONFLOW_API_KEY", "")
SILICONFLOW_MODEL = os.getenv("SILICONFLOW_MODEL", "Pro/moonshotai/Kimi-K2.5")

# ─── Tool Definitions ───

TOOL_DEFINITIONS = [
    {
        "type": "function",
        "function": {
            "name": "download_dataset",
            "description": "下载指定的数据集到本地。支持 MNIST, FashionMNIST, CIFAR-10, SVHN, Iris 等数据集。",
            "parameters": {
                "type": "object",
                "properties": {
                    "dataset_name": {
                        "type": "string",
                        "enum": ["mnist", "fashion_mnist", "cifar10", "svhn", "iris"],
                        "description": "要下载的数据集名称"
                    }
                },
                "required": ["dataset_name"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "generate_model_zoo",
            "description": "生成 Model Zoo —— 训练多个具有不同初始化的神经网络模型。这是进行流匹配训练之前的必要步骤。需要指定模型架构、数据集和模型数量。",
            "parameters": {
                "type": "object",
                "properties": {
                    "architecture": {
                        "type": "string",
                        "description": "模型架构名称，如 mlp_mnist, mlp_fashion_mnist, resnet20_cifar10"
                    },
                    "num_models": {
                        "type": "integer",
                        "description": "要训练的模型数量（推荐20-100个）",
                        "default": 30
                    },
                    "epochs": {
                        "type": "integer",
                        "description": "每个模型的训练轮数（GPU服务器推荐50，CPU推荐5）",
                        "default": 50
                    },
                    "zoo_name": {
                        "type": "string",
                        "description": "Model Zoo 的名称"
                    }
                },
                "required": ["architecture", "zoo_name"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "train_flow_matching",
            "description": "在指定的 Model Zoo 上训练流匹配模型。这将学习模型权重空间的分布，使得后续可以生成新的高质量模型权重。",
            "parameters": {
                "type": "object",
                "properties": {
                    "model_zoo_id": {
                        "type": "string",
                        "description": "要训练的 Model Zoo ID"
                    },
                    "n_iters": {
                        "type": "integer",
                        "description": "训练迭代次数（参考值30000）",
                        "default": 30000
                    },
                    "hidden_dim": {
                        "type": "integer",
                        "description": "流模型隐藏层维度（参考值512）",
                        "default": 512
                    },
                    "learning_rate": {
                        "type": "number",
                        "description": "学习率（参考值5e-4）",
                        "default": 0.0005
                    }
                },
                "required": ["model_zoo_id"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "generate_models",
            "description": "使用训练好的流匹配模型生成新的神经网络权重。",
            "parameters": {
                "type": "object",
                "properties": {
                    "checkpoint_id": {
                        "type": "string",
                        "description": "训练好的检查点 ID"
                    },
                    "n_samples": {
                        "type": "integer",
                        "description": "要生成的模型数量",
                        "default": 10
                    },
                    "n_steps": {
                        "type": "integer",
                        "description": "ODE积分步数",
                        "default": 50
                    }
                },
                "required": ["checkpoint_id"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "evaluate_models",
            "description": "评估生成的模型在测试集上的准确率。",
            "parameters": {
                "type": "object",
                "properties": {
                    "task_id": {
                        "type": "string",
                        "description": "生成任务的 ID，用于找到生成的模型"
                    }
                },
                "required": ["task_id"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "list_model_zoos",
            "description": "列出当前系统中所有的 Model Zoo。",
            "parameters": {
                "type": "object",
                "properties": {}
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "list_checkpoints",
            "description": "列出所有已保存的训练检查点。",
            "parameters": {
                "type": "object",
                "properties": {}
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_system_status",
            "description": "获取系统状态，包括 GPU 可用性、已有 Model Zoo 和检查点数量。",
            "parameters": {
                "type": "object",
                "properties": {}
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_task_status",
            "description": "查询后台任务的运行状态。在 generate_model_zoo 返回 task_id 后，必须先调用此工具确认状态为 completed 和模型数量足够，才能调用 train_flow_matching。",
            "parameters": {
                "type": "object",
                "properties": {
                    "task_id": {
                        "type": "string",
                        "description": "要查询的任务 ID"
                    }
                },
                "required": ["task_id"]
            }
        }
    }
]

SYSTEM_PROMPT = """你是 CFM-WG 系统的 AI 助手，专门帮助用户进行基于条件流匹配（Conditional Flow Matching）的神经网络权重生成。

你的能力：
1. **数据集管理**：下载 MNIST、Fashion-MNIST、CIFAR-10 等数据集
2. **Model Zoo 生成**：训练多个神经网络模型，构建 Model Zoo
3. **流匹配训练**：在 Model Zoo 上训练流匹配模型
4. **权重生成**：使用训练好的模型生成新的神经网络权重
5. **模型评估**：评估生成模型的准确率

标准工作流程（必须严格按此顺序执行）：
1. download_dataset（如果数据集尚未下载）
2. generate_model_zoo → 返回 task_id
3. 【必须等待】 get_task_status(task_id) 循环调用直到 status=="completed" 且 num_models>=10
4. train_flow_matching（只允许在第三步确认完成后调用）→ 返回 checkpoint task_id
5. 【必须等待】 get_task_status(task_id) 循环调用直到 status=="completed"
6. generate_models（只允许在第五步确认完成后调用）
7. evaluate_models（可选）

重要规则：
- 《第一条规则》此流程是严格顺序制，不允许跳过任何一步。generate_model_zoo/train_flow_matching/generate_models 每个都会返回 task_id。
- 《第二条规则》当 generate_model_zoo 返回 task_id 后，你《必须》反复调用 get_task_status 直到 status=="completed"  和 num_models 足够。**在此之前绝对不要调用 train_flow_matching**。
- 《第三条规则》当 train_flow_matching 返回 task_id 后，你《必须》反复调用 get_task_status 直到 status=="completed"  。**在此之前绝对不要调用 generate_models**。
- 《第四条规则》 get_task_status 返回 status=="running" 时，看到几%就说几%，然后再次调用 get_task_status。不要停止查询直到完成。
- 《第五条规则》 如果任务失败 (status=="failed")  ，告知用户并停止。
- 支持的架构：
- mlp_mnist: MNIST 上的 MLP (784→32→32→10, ~27K参数)
- mlp_fashion_mnist: Fashion-MNIST 上的 MLP (784→32→32→10, ~27K参数)  
- mlp_iris: Iris 上的 MLP (4→16→3, ~115参数)
- resnet20_cifar10: CIFAR-10 上的 ResNet-20 (~270K参数)

注意事项：
- MLP 模型推荐 20-50 个模型的 Model Zoo
- 训练迭代次数推荐 30000，隐藏层维度 512
- 请始终用中文回答用户"""


class SiliconFlowClient:
    """Async streaming client for SiliconFlow API."""

    def __init__(self):
        self.base_url = SILICONFLOW_BASE_URL
        self.api_key = SILICONFLOW_API_KEY
        self.model = SILICONFLOW_MODEL
        self.client = httpx.AsyncClient(timeout=120.0)

    async def close(self):
        await self.client.aclose()

    async def chat_stream(
        self,
        messages: List[Dict],
        tools: Optional[List[Dict]] = None,
        temperature: float = 0.7,
        max_tokens: int = 4096,
    ) -> AsyncGenerator[Dict, None]:
        """Stream chat completion responses."""

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
        }

        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        url = f"{self.base_url}/chat/completions"
        logger.info(f"LLM request: model={self.model}, messages={len(messages)}")

        try:
            async with self.client.stream("POST", url, headers=headers, json=payload) as resp:
                if resp.status_code != 200:
                    error_body = await resp.aread()
                    logger.error(f"LLM API error {resp.status_code}: {error_body.decode()}")
                    yield {"type": "error", "content": f"API 错误 ({resp.status_code}): {error_body.decode()[:200]}"}
                    return

                async for line in resp.aiter_lines():
                    if not line.strip():
                        continue
                    if line.startswith("data: "):
                        data_str = line[6:]
                        if data_str.strip() == "[DONE]":
                            yield {"type": "done"}
                            return
                        try:
                            data = json.loads(data_str)
                            choice = data.get("choices", [{}])[0]
                            delta = choice.get("delta", {})
                            finish_reason = choice.get("finish_reason")

                            # Reasoning content (Kimi thinking mode)
                            if "reasoning_content" in delta and delta["reasoning_content"]:
                                yield {"type": "reasoning", "content": delta["reasoning_content"]}

                            # Text content
                            if "content" in delta and delta["content"]:
                                yield {"type": "content", "content": delta["content"]}

                            # Tool calls
                            if "tool_calls" in delta:
                                for tc in delta["tool_calls"]:
                                    yield {"type": "tool_call_chunk", "data": tc}

                            if finish_reason == "tool_calls":
                                yield {"type": "tool_calls_complete"}
                            elif finish_reason == "stop":
                                yield {"type": "done"}
                                return

                        except json.JSONDecodeError:
                            continue

        except httpx.TimeoutException:
            yield {"type": "error", "content": "请求超时，请重试"}
        except Exception as e:
            logger.error(f"LLM stream error: {e}")
            yield {"type": "error", "content": f"连接错误: {str(e)}"}

    async def chat_with_tools(
        self,
        messages: List[Dict],
        tool_executor,  # callable(name, args) -> result
        max_rounds: int = 5,
    ) -> AsyncGenerator[Dict, None]:
        """
        Full conversation loop with tool calling support.
        Yields streaming chunks for the frontend to display.
        """

        current_messages = list(messages)
        current_messages.insert(0, {"role": "system", "content": SYSTEM_PROMPT})

        for round_num in range(max_rounds):
            # Accumulate tool calls from stream
            tool_calls_acc = {}
            full_content = ""
            full_reasoning = ""

            async for chunk in self.chat_stream(
                current_messages,
                tools=TOOL_DEFINITIONS,
            ):
                if chunk["type"] == "reasoning":
                    full_reasoning += chunk["content"]
                    yield chunk

                elif chunk["type"] == "content":
                    full_content += chunk["content"]
                    yield chunk

                elif chunk["type"] == "tool_call_chunk":
                    tc = chunk["data"]
                    idx = tc.get("index", 0)
                    if idx not in tool_calls_acc:
                        tool_calls_acc[idx] = {
                            "id": tc.get("id", f"call_{idx}"),
                            "type": "function",
                            "function": {"name": "", "arguments": ""}
                        }
                    if "function" in tc:
                        if "name" in tc["function"] and tc["function"]["name"]:
                            tool_calls_acc[idx]["function"]["name"] = tc["function"]["name"]
                        if "arguments" in tc["function"]:
                            tool_calls_acc[idx]["function"]["arguments"] += tc["function"]["arguments"]
                    # Update id if provided
                    if "id" in tc and tc["id"]:
                        tool_calls_acc[idx]["id"] = tc["id"]

                elif chunk["type"] == "tool_calls_complete":
                    break

                elif chunk["type"] == "error":
                    yield chunk
                    return

                elif chunk["type"] == "done":
                    if not tool_calls_acc:
                        return  # Normal completion, no tool calls

            # If we have tool calls, execute them
            if tool_calls_acc:
                tool_calls_list = [tool_calls_acc[idx] for idx in sorted(tool_calls_acc.keys())]

                # Add assistant message with tool calls
                # CRITICAL: Kimi-K2.5 thinking mode requires reasoning_content
                assistant_msg = {
                    "role": "assistant",
                    "content": full_content or "",
                    "reasoning_content": full_reasoning or "",
                    "tool_calls": tool_calls_list
                }
                current_messages.append(assistant_msg)

                for tc in tool_calls_list:
                    func_name = tc["function"]["name"]
                    try:
                        func_args = json.loads(tc["function"]["arguments"])
                    except json.JSONDecodeError:
                        func_args = {}

                    yield {
                        "type": "tool_start",
                        "name": func_name,
                        "args": func_args,
                        "call_id": tc["id"]
                    }

                    # Execute the tool
                    try:
                        result = await tool_executor(func_name, func_args)
                        result_str = json.dumps(result, ensure_ascii=False) if isinstance(result, dict) else str(result)
                    except Exception as e:
                        result_str = json.dumps({"error": str(e)}, ensure_ascii=False)
                        logger.error(f"Tool execution error ({func_name}): {e}")

                    yield {
                        "type": "tool_result",
                        "name": func_name,
                        "result": result_str,
                        "call_id": tc["id"]
                    }

                    # Add tool result to message history
                    current_messages.append({
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "content": result_str
                    })

                # Continue conversation for LLM to process tool results
                continue
            else:
                # No tool calls — we're done
                return

        # Max rounds reached
        yield {"type": "content", "content": "\n\n[已达到最大工具调用轮次]"}


# ─── Tool Executor ───

class ToolExecutor:
    """Executes tool calls from the LLM by delegating to app managers."""

    def __init__(self, app_context):
        """
        app_context should provide:
          - zoo_manager: ModelZooManager
          - checkpoint_manager: CheckpointManager
          - task_manager: TaskManager
          - run_training(config) -> task_id
          - run_generation(config) -> task_id
          - run_evaluation(task_id) -> results
        """
        self.ctx = app_context

    async def execute(self, name: str, args: Dict) -> Dict:
        """Execute a tool call and return result dict."""
        logger.info(f"Executing tool: {name}({args})")

        if name == "download_dataset":
            return await self._download_dataset(args)
        elif name == "generate_model_zoo":
            return await self._generate_model_zoo(args)
        elif name == "train_flow_matching":
            return await self._train_flow_matching(args)
        elif name == "generate_models":
            return await self._generate_models(args)
        elif name == "evaluate_models":
            return await self._evaluate_models(args)
        elif name == "list_model_zoos":
            return await self._list_model_zoos(args)
        elif name == "list_checkpoints":
            return await self._list_checkpoints(args)
        elif name == "get_system_status":
            return await self._get_system_status(args)
        elif name == "get_task_status":
            return await self._get_task_status(args)
        else:
            return {"error": f"未知工具: {name}"}

    async def _download_dataset(self, args):
        dataset_name = args.get("dataset_name", "")
        try:
            import torch
            from core.utils import get_data_loader
            # This will trigger download if needed
            loader = get_data_loader(dataset_name, batch_size=32)
            n_samples = len(loader.dataset)
            return {
                "success": True,
                "dataset": dataset_name,
                "test_samples": n_samples,
                "message": f"数据集 {dataset_name} 已就绪，共 {n_samples} 个测试样本"
            }
        except Exception as e:
            return {"success": False, "error": str(e)}

    async def _generate_model_zoo(self, args):
        try:
            architecture = args["architecture"]
            zoo_name = args["zoo_name"]
            num_models = args.get("num_models", 30)
            epochs = args.get("epochs", 5)

            # Create the zoo
            zoo = self.ctx["zoo_manager"].create_model_zoo(
                zoo_name, architecture,
                args.get("dataset", architecture.split("_", 1)[-1] if "_" in architecture else "unknown")
            )

            # Run model zoo generation in background
            task_id = self.ctx["task_manager"].create_task("model_zoo_generation")
            self.ctx["task_manager"].update_task(task_id, status="running",
                                                  message=f"正在生成 {num_models} 个 {architecture} 模型...")

            # Start background generation in thread pool (NOT asyncio task — torch blocks the event loop)
            loop = asyncio.get_event_loop()
            loop.run_in_executor(None, self._run_zoo_generation,
                task_id, zoo["id"], architecture, num_models, epochs
            )

            return {
                "success": True,
                "zoo_id": zoo["id"],
                "task_id": task_id,
                "message": f"Model Zoo '{zoo_name}' 已创建 (ID: {zoo['id']})，正在后台生成 {num_models} 个模型"
            }
        except Exception as e:
            return {"success": False, "error": str(e)}

    def _run_zoo_generation(self, task_id, zoo_id, architecture, num_models, epochs):
        """Background model zoo generation — runs in thread pool, NOT event loop."""
        import torch
        from core.models import MODEL_CLASSES, DATASET_CONFIGS
        from core.utils import get_train_data_loader, get_data_loader

        try:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

            # Determine model class and dataset
            if architecture not in MODEL_CLASSES:
                raise ValueError(f"不支持的架构: {architecture}")

            model_cls = MODEL_CLASSES[architecture]
            config = DATASET_CONFIGS.get(architecture, {})
            dataset_name = config.get("dataset", "mnist")

            train_loader = get_train_data_loader(dataset_name, batch_size=64)
            test_loader = get_data_loader(dataset_name, batch_size=64)

            zoo_dir = self.ctx["zoo_manager"].base_dir / zoo_id
            zoo_dir.mkdir(parents=True, exist_ok=True)

            for seed in range(num_models):
                torch.manual_seed(seed)
                if callable(model_cls):
                    model = model_cls() if architecture.startswith("resnet") else model_cls(seed=seed)
                else:
                    model = model_cls(seed=seed)
                model = model.to(device)

                optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
                criterion = torch.nn.CrossEntropyLoss()

                for epoch in range(epochs):
                    model.train()
                    for xb, yb in train_loader:
                        xb, yb = xb.to(device), yb.to(device)
                        optimizer.zero_grad()
                        out = model(xb)
                        loss = criterion(out, yb)
                        loss.backward()
                        optimizer.step()

                # Save model
                model_path = zoo_dir / f"model_seed{seed}.pt"
                torch.save(model.state_dict(), str(model_path))

                progress = (seed + 1) / num_models * 100
                self.ctx["task_manager"].update_task(
                    task_id, progress=progress,
                    message=f"已完成 {seed + 1}/{num_models} 个模型"
                )
                logger.info(f"[Model Zoo] task={task_id} model {seed + 1}/{num_models} done ({progress:.1f}%)")

                # Free memory
                del model, optimizer
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            # Update zoo metadata
            zoo_info = self.ctx["zoo_manager"].get_model_zoo(zoo_id)
            if zoo_info:
                zoo_info["num_models"] = num_models
                self.ctx["zoo_manager"]._save_metadata()

            self.ctx["task_manager"].update_task(
                task_id, status="completed", progress=100,
                message=f"Model Zoo 生成完成，共 {num_models} 个模型",
                result={"zoo_id": zoo_id, "num_models": num_models}
            )

        except Exception as e:
            logger.error(f"Zoo generation error: {e}\n{traceback.format_exc()}")
            self.ctx["task_manager"].update_task(
                task_id, status="failed",
                message=f"生成失败: {str(e)}"
            )

    async def _get_task_status(self, args):
        """Query the status of a background task. LLM calls this to wait for zoo/training completion."""
        task_id = args.get("task_id", "")
        task = self.ctx["task_manager"].get_task(task_id)
        if not task:
            return {"error": f"任务 {task_id} 不存在"}

        result = {
            "task_id": task_id,
            "task_type": task.get("task_type"),
            "status": task.get("status"),
            "progress": task.get("progress", 0),
            "message": task.get("message", ""),
        }

        # For zoo generation, also report how many .pt files are actually present
        if task.get("task_type") == "model_zoo_generation":
            import glob, pathlib
            zoo_dir = self.ctx["zoo_manager"].base_dir
            # Find the zoo from the task message or result
            task_result = task.get("result") or {}
            zoo_id = task_result.get("zoo_id")
            num_files = 0
            if zoo_id:
                files = list(pathlib.Path(zoo_dir / zoo_id).glob("*.pt"))
                num_files = len(files)
            elif task.get("status") == "running":
                # Grep all zoo dirs for the most recently modified
                result["note"] = "正在生成中，请继续等待..."
            result["num_models"] = num_files

        if task.get("status") == "running":
            result["advice"] = "任务运行中，请稍候再次调用 get_task_status 查询进度"
        elif task.get("status") == "completed":
            result["advice"] = "任务已完成，可以继续下一步"
            if task.get("result"):
                result["result"] = task["result"]
        elif task.get("status") == "failed":
            result["advice"] = "任务失败，请告知用户"
        return result

    async def _train_flow_matching(self, args):
        try:
            model_zoo_id = args["model_zoo_id"]
            n_iters = args.get("n_iters", 30000)   # reference: 30000
            hidden_dim = args.get("hidden_dim", 512)  # reference: 512
            lr = args.get("learning_rate", 5e-4)     # reference: 5e-4

            # === CRITICAL: Block-wait until zoo generation is complete ===
            # Poll every 30s for up to 120 minutes to let zoo model generation finish.
            import pathlib
            zoo_dir = self.ctx["zoo_manager"].base_dir / model_zoo_id
            zoo_info = self.ctx["zoo_manager"].get_model_zoo(model_zoo_id)
            if not zoo_info:
                return {"success": False, "error": f"Model Zoo {model_zoo_id} 不存在"}

            expected_models = zoo_info.get("num_models", 0)
            if expected_models < 2:
                # zoo just created, grab expected count from running task
                expected_models = 10  # conservative minimum

            max_wait_secs = 120 * 60  # 120 minutes
            waited = 0
            poll_interval = 30  # seconds

            while waited < max_wait_secs:
                existing_files = list(zoo_dir.glob("*.pt")) if zoo_dir.exists() else []
                n_done = len(existing_files)

                # Also check if any zoo generation task is still running for this zoo
                tasks = self.ctx["task_manager"].get_all_tasks()
                zoo_task_running = any(
                    t.get("task_type") == "model_zoo_generation"
                    and t.get("status") == "running"
                    for t in tasks.values()
                )

                if not zoo_task_running and n_done >= 2:
                    logger.info(f"[train_flow_matching] Zoo ready: {n_done} models, starting training")
                    break

                logger.info(
                    f"[train_flow_matching] Waiting for zoo {model_zoo_id}: "
                    f"{n_done}/{expected_models} models, zoo_task_running={zoo_task_running}, "
                    f"waited={waited}s"
                )

                # Return a progress status to the LLM so it knows we're waiting
                if waited == 0:
                    # First check — give immediate feedback
                    return {
                        "success": False,
                        "waiting_for_zoo": True,
                        "models_done": n_done,
                        "expected": expected_models,
                        "message": (
                            f"Model Zoo 尚未完成 ({n_done}/{expected_models} 个模型已生成)。"
                            "请调用 get_task_status 查询 Zoo 生成任务状态，"
                            "待完成后再调用 train_flow_matching。"
                        ),
                    }

                await asyncio.sleep(poll_interval)
                waited += poll_interval

            existing_files = list(zoo_dir.glob("*.pt")) if zoo_dir.exists() else []
            if len(existing_files) < 2:
                return {
                    "success": False,
                    "error": f"Model Zoo {model_zoo_id} 超时，当前只有 {len(existing_files)} 个模型"
                }

            task_id = self.ctx["task_manager"].create_task("training")
            self.ctx["task_manager"].update_task(task_id, status="running",
                                                  message="正在启动流匹配训练...")

            # Start training in thread pool (NOT asyncio task — torch blocks the event loop)
            loop = asyncio.get_event_loop()
            loop.run_in_executor(None, self._run_training,
                task_id, model_zoo_id, n_iters, hidden_dim, lr
            )

            return {
                "success": True,
                "task_id": task_id,
                "message": (
                    f"训练任务已启动 (Task ID: {task_id})，共 {len(existing_files)} 个 zoo 模型。"
                    "请立即调用 get_task_status 查询训练进度，"
                    "待 status==completed 后再调用 generate_models。"
                )
            }
        except Exception as e:
            return {"success": False, "error": str(e)}

    def _run_training(self, task_id, zoo_id, n_iters, hidden_dim, lr):
        """Background flow matching training — runs in thread pool, NOT event loop."""
        import torch
        import numpy as np
        from torch.utils.data import DataLoader, TensorDataset
        from sklearn.decomposition import IncrementalPCA
        from core.flow_matching import FlowMatching, WeightSpaceFlowModel
        from core.models import MODEL_CLASSES, DATASET_CONFIGS
        from core.weight_space_objects import WeightSpaceObjectMLP, WeightSpaceObjectResnet

        try:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

            # Load model zoo
            zoo_info = self.ctx["zoo_manager"].get_model_zoo(zoo_id)
            if not zoo_info:
                raise ValueError(f"Model Zoo {zoo_id} 不存在")

            architecture = zoo_info["architecture"]
            config = DATASET_CONFIGS.get(architecture, {})
            model_cls = MODEL_CLASSES.get(architecture)
            if not model_cls:
                raise ValueError(f"不支持的架构: {architecture}")

            # Load all models and flatten weights
            zoo_dir = self.ctx["zoo_manager"].base_dir / zoo_id
            model_files = sorted(zoo_dir.glob("*.pt"))

            if not model_files:
                raise ValueError(f"Model Zoo {zoo_id} 中没有模型文件")

            flat_weights = []
            for mf in model_files:
                model = model_cls() if architecture.startswith("resnet") else model_cls()
                model.load_state_dict(torch.load(str(mf), map_location='cpu'))

                if "mlp" in architecture:
                    weights = [p.data.detach() for n, p in model.named_parameters() if 'weight' in n]
                    biases = [p.data.detach() for n, p in model.named_parameters() if 'bias' in n]
                    wso = WeightSpaceObjectMLP(weights, biases)
                elif "resnet" in architecture:
                    weights = [p.data.detach() for n, p in model.named_parameters() if 'weight' in n]
                    biases = [p.data.detach() for n, p in model.named_parameters() if 'bias' in n]
                    wso = WeightSpaceObjectResnet(weights, biases)
                else:
                    flat_w = torch.cat([p.data.flatten() for p in model.parameters()])
                    flat_weights.append(flat_w)
                    del model
                    continue

                flat_weights.append(wso.flatten(device='cpu'))
                del model

            flat_target_weights = torch.stack(flat_weights).to(device)
            flat_dim = flat_target_weights.shape[1]

            self.ctx["task_manager"].update_task(
                task_id, progress=5,
                message=f"已加载 {len(model_files)} 个模型，权重维度: {flat_dim:,}"
            )

            # PCA — always apply with 99 components matching reference constants.json
            n_models_loaded = flat_target_weights.shape[0]
            pca_comp = min(99, n_models_loaded - 1, flat_dim)
            ipca = IncrementalPCA(n_components=pca_comp,
                                  batch_size=max(pca_comp + 1, 10))
            flat_latent = ipca.fit_transform(flat_target_weights.cpu().numpy())
            target_tensor = torch.tensor(flat_latent, dtype=torch.float32)
            actual_dim = target_tensor.shape[1]
            logger.info(f"[Training] PCA: {flat_dim:,} → {actual_dim} (var: {ipca.explained_variance_ratio_.sum():.2%})")
            self.ctx["task_manager"].update_task(
                task_id, progress=10,
                message=f"PCA降维: {flat_dim:,} → {actual_dim}"
            )

            # source_std = 0.01 fixed, as per reference constants.json (NOT target_tensor.std())
            SOURCE_STD = 0.01
            source_tensor = torch.randn_like(target_tensor) * SOURCE_STD
            logger.info(f"[Training] source_std={SOURCE_STD} (fixed), target_std={target_tensor.std().item():.6f}")

            # batch_size=8 as per reference
            batch_size = min(8, n_models_loaded)
            batch_size = max(batch_size, 2)
            sourceloader = DataLoader(TensorDataset(source_tensor),
                                       batch_size=batch_size, shuffle=True, drop_last=True)
            targetloader = DataLoader(TensorDataset(target_tensor),
                                       batch_size=batch_size, shuffle=True, drop_last=True)

            # Build flow model
            flow_model = WeightSpaceFlowModel(actual_dim, hidden_dim).to(device)
            cfm = FlowMatching(
                sourceloader=sourceloader,
                targetloader=targetloader,
                model=flow_model,
                mode="velocity",
                t_dist="uniform",
                device=device
            )
            cfm.input_dim = actual_dim

            # Progress callback
            def on_progress(step, total, loss):
                pct = 10 + int(step / total * 85)
                self.ctx["task_manager"].update_task(
                    task_id, progress=pct,
                    message=f"训练中: {step}/{total}, loss={loss:.6f}"
                )
                if step % 100 == 0 or step == total:
                    logger.info(f"[Training] task={task_id} step={step}/{total} loss={loss:.6f} ({pct}%)")
            cfm.set_progress_callback(on_progress)

            optimizer = torch.optim.AdamW(flow_model.parameters(), lr=lr,
                                           weight_decay=1e-5, betas=(0.9, 0.95))
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=n_iters, eta_min=1e-6)

            # Train — patience=100 matches reference
            cfm.train(n_iters=n_iters, optimizer=optimizer, scheduler=scheduler,
                      sigma=0.001, patience=100, log_freq=50)

            # Save checkpoint
            checkpoint_id = f"ckpt_{zoo_id}_{n_iters}"
            ckpt_data = {
                "model_state_dict": flow_model.state_dict(),
                "best_loss": cfm.best_loss,
                "config": {
                    "zoo_id": zoo_id, "architecture": architecture,
                    "actual_dim": actual_dim, "hidden_dim": hidden_dim,
                    "flat_dim": flat_dim, "n_iters": n_iters,
                    "source_std": SOURCE_STD  # fixed 0.01 matching reference
                }
            }
            if cfm.best_model_state:
                ckpt_data["best_model_state"] = cfm.best_model_state
            if ipca is not None:
                import pickle
                ckpt_data["pca"] = pickle.dumps(ipca)

            ckpt_dir = self.ctx["checkpoint_manager"].base_dir
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            torch.save(ckpt_data, str(ckpt_dir / f"{checkpoint_id}.pt"))

            self.ctx["checkpoint_manager"].checkpoints[checkpoint_id] = {
                "id": checkpoint_id, "zoo_id": zoo_id,
                "architecture": architecture, "best_loss": cfm.best_loss,
                "n_iters": n_iters, "hidden_dim": hidden_dim
            }
            self.ctx["checkpoint_manager"]._save_metadata()

            self.ctx["task_manager"].update_task(
                task_id, status="completed", progress=100,
                message=f"训练完成！最佳loss: {cfm.best_loss:.6f}",
                result={"checkpoint_id": checkpoint_id, "best_loss": cfm.best_loss}
            )

            del flow_model, cfm, optimizer, scheduler
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        except Exception as e:
            logger.error(f"Training error: {e}\n{traceback.format_exc()}")
            self.ctx["task_manager"].update_task(
                task_id, status="failed", message=f"训练失败: {str(e)}"
            )

    async def _generate_models(self, args):
        try:
            checkpoint_id = args["checkpoint_id"]
            n_samples = args.get("n_samples", 10)
            n_steps = args.get("n_steps", 100)  # reference uses 100 steps

            # === CRITICAL: Verify the checkpoint .pt file actually exists ===
            # If training is still running, the file won't exist yet.
            ckpt_path = self.ctx["checkpoint_manager"].base_dir / f"{checkpoint_id}.pt"
            if not ckpt_path.exists():
                # Check if there's a running training task
                tasks = self.ctx["task_manager"].get_all_tasks()
                training_task = next(
                    (t for t in tasks.values()
                     if t.get("task_type") == "training" and t.get("status") == "running"),
                    None
                )
                if training_task:
                    return {
                        "success": False,
                        "waiting_for_training": True,
                        "checkpoint_id": checkpoint_id,
                        "training_task_id": training_task.get("task_id"),
                        "message": (
                            f"训练任务仍在运行中（{training_task.get('progress', 0):.0f}%），"
                            f"检查点 {checkpoint_id} 尚未生成。"
                            "请调用 get_task_status 查询训练进度，"
                            "待 status==completed 后再调用 generate_models。"
                        ),
                    }
                else:
                    return {
                        "success": False,
                        "error": (
                            f"检查点 {checkpoint_id} 不存在。"
                            "请先调用 list_checkpoints 查看可用的检查点，"
                            "或先完成训练后再生成。"
                        ),
                    }

            task_id = self.ctx["task_manager"].create_task("generation")
            self.ctx["task_manager"].update_task(task_id, status="running",
                                                  message="正在生成模型...")

            # Start generation in thread pool (NOT asyncio task — torch blocks the event loop)
            loop = asyncio.get_event_loop()
            loop.run_in_executor(None, self._run_generation,
                task_id, checkpoint_id, n_samples, n_steps
            )

            return {
                "success": True,
                "task_id": task_id,
                "message": (
                    f"生成任务已启动 (Task ID: {task_id})，将生成 {n_samples} 个模型。"
                    "请调用 get_task_status 查询生成进度。"
                )
            }
        except Exception as e:
            return {"success": False, "error": str(e)}



    def _run_generation(self, task_id, checkpoint_id, n_samples, n_steps):
        """Background model generation — runs in thread pool, NOT event loop."""
        import torch
        import pickle
        from core.flow_matching import FlowMatching, WeightSpaceFlowModel
        from core.models import MODEL_CLASSES, DATASET_CONFIGS
        from core.weight_space_objects import WeightSpaceObjectMLP, WeightSpaceObjectResnet
        from core.utils import evaluate_model, get_data_loader, recalibrate_bn_stats

        try:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

            # Load checkpoint
            ckpt_dir = self.ctx["checkpoint_manager"].base_dir
            ckpt_path = ckpt_dir / f"{checkpoint_id}.pt"
            if not ckpt_path.exists():
                raise ValueError(f"检查点 {checkpoint_id} 不存在")

            ckpt = torch.load(str(ckpt_path), map_location=device)
            config = ckpt["config"]
            actual_dim = config["actual_dim"]
            hidden_dim = config["hidden_dim"]
            source_std = config["source_std"]
            architecture = config["architecture"]

            # Restore PCA
            ipca = None
            if "pca" in ckpt:
                ipca = pickle.loads(ckpt["pca"])

            # Build flow model
            flow_model = WeightSpaceFlowModel(actual_dim, hidden_dim).to(device)
            best_state = ckpt.get("best_model_state", ckpt["model_state_dict"])
            flow_model.load_state_dict(best_state)
            flow_model.eval()

            # Generate
            with torch.no_grad():
                random_flat = torch.randn(n_samples, actual_dim, device=device) * source_std
                cfm = FlowMatching(
                    sourceloader=None, targetloader=None,
                    model=flow_model, mode="velocity", device=device
                )
                cfm.best_model_state = best_state
                # Use 100-step RK4 matching reference integration_steps/method
                generated_flat = cfm.map(random_flat, n_steps=n_steps, method="rk4")

            # Inverse PCA
            if ipca is not None:
                generated_flat = ipca.inverse_transform(generated_flat.cpu().numpy())
                generated_flat = torch.tensor(generated_flat, dtype=torch.float32, device=device)

            # Reconstruct models
            model_cls = MODEL_CLASSES.get(architecture)
            ds_config = DATASET_CONFIGS.get(architecture, {})
            generated_models = []

            for i in range(n_samples):
                if "mlp" in architecture:
                    layer_layout = ds_config.get("layer_layout", [784, 32, 32, 10])
                    new_wso = WeightSpaceObjectMLP.from_flat(
                        generated_flat[i], layer_layout, device=device
                    )
                    model = model_cls()
                    for idx in range(len(new_wso.weights)):
                        getattr(model, f'fc{idx + 1}').weight.data = new_wso.weights[idx].clone()
                        getattr(model, f'fc{idx + 1}').bias.data = new_wso.biases[idx].clone()
                    generated_models.append(model.to(device))

                elif "resnet" in architecture:
                    ref_model = model_cls()
                    weight_shapes = [tuple(p.shape) for n, p in ref_model.named_parameters() if 'weight' in n]
                    bias_shapes = [tuple(p.shape) for n, p in ref_model.named_parameters() if 'bias' in n]
                    new_wso = WeightSpaceObjectResnet.from_flat(
                        generated_flat[i], weight_shapes, bias_shapes, device=device
                    )
                    model = model_cls()
                    w_idx, b_idx = 0, 0
                    with torch.no_grad():
                        for name, param in model.named_parameters():
                            if 'weight' in name and w_idx < len(new_wso.weights):
                                param.copy_(new_wso.weights[w_idx])
                                w_idx += 1
                            elif 'bias' in name and b_idx < len(new_wso.biases):
                                param.copy_(new_wso.biases[b_idx])
                                b_idx += 1
                    model = recalibrate_bn_stats(model, device, dataset=ds_config.get('dataset', 'cifar10'))
                    generated_models.append(model.to(device))

                self.ctx["task_manager"].update_task(
                    task_id, progress=int((i + 1) / n_samples * 80),
                    message=f"已重建 {i + 1}/{n_samples} 个模型"
                )
                logger.info(f"[Generation] task={task_id} rebuilt {i + 1}/{n_samples} models")

            # Evaluate
            test_loader = get_data_loader(ds_config.get("dataset", "mnist"), batch_size=64)
            accuracies = []
            for model in generated_models:
                acc = evaluate_model(model, test_loader, device)
                accuracies.append(acc)

            import numpy as np
            mean_acc = np.mean(accuracies)
            std_acc = np.std(accuracies)

            # Save generated models
            gen_dir = self.ctx["checkpoint_manager"].base_dir / f"generated_{task_id}"
            gen_dir.mkdir(parents=True, exist_ok=True)
            for i, model in enumerate(generated_models):
                torch.save(model.state_dict(), str(gen_dir / f"gen_model_{i}.pt"))

            self.ctx["task_manager"].update_task(
                task_id, status="completed", progress=100,
                message=f"生成完成！平均准确率: {mean_acc:.2f}% ± {std_acc:.2f}%",
                result={
                    "n_samples": n_samples,
                    "mean_accuracy": round(mean_acc, 2),
                    "std_accuracy": round(std_acc, 2),
                    "accuracies": [round(a, 2) for a in accuracies],
                    "download_dir": str(gen_dir)
                }
            )

        except Exception as e:
            logger.error(f"Generation error: {e}\n{traceback.format_exc()}")
            self.ctx["task_manager"].update_task(
                task_id, status="failed", message=f"生成失败: {str(e)}"
            )

    async def _evaluate_models(self, args):
        task_id = args.get("task_id", "")
        task = self.ctx["task_manager"].get_task(task_id)
        if not task:
            return {"error": f"任务 {task_id} 不存在"}
        if task.get("status") != "completed":
            return {"status": task.get("status"), "message": task.get("message", "任务未完成")}
        return {"success": True, "result": task.get("result", {})}

    async def _list_model_zoos(self, args):
        zoos = self.ctx["zoo_manager"].list_model_zoos()
        return {"model_zoos": zoos, "total": len(zoos)}

    async def _list_checkpoints(self, args):
        ckpts = self.ctx["checkpoint_manager"].list_checkpoints()
        return {"checkpoints": ckpts, "total": len(ckpts)}

    async def _get_system_status(self, args):
        import torch
        return {
            "cuda_available": torch.cuda.is_available(),
            "device": str(torch.device("cuda" if torch.cuda.is_available() else "cpu")),
            "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "model_zoos": len(self.ctx["zoo_manager"].model_zoos),
            "checkpoints": len(self.ctx["checkpoint_manager"].checkpoints),
        }
