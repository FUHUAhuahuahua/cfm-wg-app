#!/bin/bash
# =====================================================
# CFM-WG 非 Docker 部署脚本
# 适用于华为云/阿里云 Ubuntu 22.04 (2核2G)
# 前端已在本地构建，服务器无需 Node.js
# =====================================================

set -e

APP_DIR="/opt/cfm-wg"
BACKEND_PORT=8091

echo "=============================================="
echo "  CFM-WG 部署脚本 (非 Docker)"
echo "=============================================="

# --------------------------------------------------
# 1. 检查前端构建文件
# --------------------------------------------------
if [ ! -d "$APP_DIR/frontend/build" ]; then
    echo "错误: 未找到 $APP_DIR/frontend/build 目录"
    echo "请先在本地构建前端，然后上传 build 文件夹:"
    echo "  scp -r ./frontend/build root@<IP>:$APP_DIR/frontend/build"
    exit 1
fi
echo ">>> 前端构建文件已就绪"

# --------------------------------------------------
# 2. 安装系统依赖
# --------------------------------------------------
echo ""
echo ">>> [1/4] 安装系统依赖..."
apt-get update
apt-get install -y python3 python3-pip python3-venv nginx gcc g++

echo "Python: $(python3 --version)"

# --------------------------------------------------
# 3. 配置 pip 国内源 + 安装后端依赖
# --------------------------------------------------
echo ""
echo ">>> [2/4] 安装后端依赖..."

mkdir -p ~/.pip
cat > ~/.pip/pip.conf <<'EOF'
[global]
index-url = https://mirrors.aliyun.com/pypi/simple/
trusted-host = mirrors.aliyun.com
EOF

cd "$APP_DIR"

python3 -m venv venv
source venv/bin/activate

# CPU 版 PyTorch
pip install --no-cache-dir \
    torch==2.1.2+cpu torchvision==0.16.2+cpu \
    --index-url https://download.pytorch.org/whl/cpu

# 其他依赖
pip install --no-cache-dir -r backend/requirements.txt

deactivate

# --------------------------------------------------
# 4. 配置 Nginx
# --------------------------------------------------
echo ""
echo ">>> [3/4] 配置 Nginx..."

cat > /etc/nginx/sites-available/cfm-wg <<EOF
server {
    listen 80;
    server_name _;

    root $APP_DIR/frontend/build;
    index index.html;

    location / {
        try_files \$uri \$uri/ /index.html;
    }

    location /api/ {
        proxy_pass http://127.0.0.1:$BACKEND_PORT/api/;
        proxy_set_header Host \$host;
        proxy_set_header X-Real-IP \$remote_addr;
        proxy_set_header X-Forwarded-For \$proxy_add_x_forwarded_for;
        proxy_http_version 1.1;
        proxy_set_header Connection "";
        proxy_buffering off;
        proxy_read_timeout 300s;
    }
}
EOF

ln -sf /etc/nginx/sites-available/cfm-wg /etc/nginx/sites-enabled/cfm-wg
rm -f /etc/nginx/sites-enabled/default

nginx -t && systemctl restart nginx
echo "Nginx 配置完成"

# --------------------------------------------------
# 5. 配置 systemd 后端服务
# --------------------------------------------------
echo ""
echo ">>> [4/4] 配置后端服务..."

cat > /etc/systemd/system/cfm-wg-backend.service <<EOF
[Unit]
Description=CFM-WG Backend API Server
After=network.target

[Service]
Type=simple
User=root
WorkingDirectory=$APP_DIR/backend
Environment=PYTHONUNBUFFERED=1
Environment=PYTHONDONTWRITEBYTECODE=1
ExecStart=$APP_DIR/venv/bin/uvicorn app:app --host 0.0.0.0 --port $BACKEND_PORT --workers 1
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target
EOF

systemctl daemon-reload
systemctl enable cfm-wg-backend
systemctl restart cfm-wg-backend

# --------------------------------------------------
# 完成
# --------------------------------------------------
echo ""
echo "=============================================="
echo "  部署完成!"
echo "  前端: http://<服务器IP>"
echo "  API:  http://<服务器IP>/api/docs"
echo ""
echo "  管理命令:"
echo "    systemctl status cfm-wg-backend  # 查看状态"
echo "    systemctl restart cfm-wg-backend # 重启后端"
echo "    journalctl -u cfm-wg-backend -f  # 查看日志"
echo "=============================================="
