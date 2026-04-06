#!/bin/bash
# =====================================================
# CFM-WG Docker 部署脚本
# 适用于阿里云ECS (Ubuntu 22.04)
# =====================================================

set -e

# 颜色定义
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

PROJECT_DIR="/opt/cfm-wg-app"
BACKEND_PORT=8091
FRONTEND_PORT=80

echo_info() {
    echo -e "${GREEN}[INFO]${NC} $1"
}
echo_warn() {
    echo -e "${YELLOW}[WARN]${NC} $1"
}
echo_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# =====================================================
# 检查root权限
# =====================================================
if [ "$EUID" -ne 0 ]; then
    echo_error "请使用 root 用户运行"
    echo_info "运行: sudo bash deploy-docker.sh"
    exit 1
fi

echo ""
echo "=============================================="
echo "  CFM-WG Docker 部署脚本"
echo "=============================================="
echo ""

# =====================================================
# 1. 安装Docker
# =====================================================
echo_info "[1/6] 安装 Docker..."

if command -v docker &> /dev/null; then
    echo_warn "Docker 已安装: $(docker --version)"
else
    curl -fsSL https://get.docker.com | sh
    systemctl enable docker
    systemctl start docker
    echo_info "Docker 安装完成"
fi

# 安装Docker Compose
if command -v docker-compose &> /dev/null; then
    echo_warn "Docker Compose 已安装: $(docker-compose --version)"
else
    COMPOSE_VERSION="v2.24.0"
    curl -L "https://github.com/docker/compose/releases/download/${COMPOSE_VERSION}/docker-compose-$(uname -s)-$(uname -m)" -o /usr/local/bin/docker-compose
    chmod +x /usr/local/bin/docker-compose
    ln -sf /usr/local/bin/docker-compose /usr/bin/docker-compose
    echo_info "Docker Compose 安装完成"
fi

# 配置Docker国内镜像（加速）
if [ ! -f /etc/docker/daemon.json ]; then
    mkdir -p /etc/docker
    cat > /etc/docker/daemon.json <<'EOF'
{
    "registry-mirrors": [
        "https://docker.mirrors.aliyun.com",
        "https://hub-mirror.c.163.com"
    ]
}
EOF
    systemctl restart docker
    echo_info "配置Docker国内镜像加速"
fi

# =====================================================
# 2. 创建项目目录并上传代码
# =====================================================
echo_info "[2/6] 准备项目文件..."

mkdir -p "$PROJECT_DIR"
cd "$PROJECT_DIR"

# 检查是否有Git仓库
if git remote get-url origin &> /dev/null; then
    GIT_URL=$(git remote get-url origin)
    echo_info "检测到Git仓库: $GIT_URL"

    if [ -d "$PROJECT_DIR/.git" ]; then
        echo_info "更新代码中..."
        git pull origin master 2>/dev/null || git pull origin main 2>/dev/null || echo_warn "无法更新，请手动拉取"
    else
        echo_info "克隆仓库中..."
        git clone "$GIT_URL" "$PROJECT_DIR"
    fi
else
    echo_warn "未检测到Git仓库，使用当前目录文件"
    # 如果是在本地运行，直接复制
    SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
    if [ "$SCRIPT_DIR" != "$PROJECT_DIR" ]; then
        echo_info "复制项目文件到服务器..."
        # 提示用户手动上传
        echo_info "请将项目文件上传到 $PROJECT_DIR"
        echo_info "上传命令: scp -r . root@服务器IP:/opt/cfm-wg-app"
    fi
fi

# 检查必要文件
if [ ! -f "$PROJECT_DIR/docker-compose.yml" ]; then
    echo_error "缺少 docker-compose.yml 文件"
    exit 1
fi

echo_info "项目文件已就绪"

# =====================================================
# 3. 构建Docker镜像
# =====================================================
echo_info "[3/6] 构建Docker镜像（首次可能需要10+分钟）..."

cd "$PROJECT_DIR"
docker-compose build

echo_info "镜像构建完成"

# =====================================================
# 4. 启动服务
# =====================================================
echo_info "[4/6] 启动服务..."

# 停止旧容器（如果存在）
docker-compose down 2>/dev/null || true

# 启动新容器
docker-compose up -d

# 等待服务启动
echo_info "等待服务启动..."
sleep 15

# =====================================================
# 5. 检查服务状态
# =====================================================
echo_info "[5/6] 检查服务状态..."

# 检查容器状态
BACKEND_RUNNING=$(docker-compose ps backend | grep -c "Up" || echo "0")
FRONTEND_RUNNING=$(docker-compose ps frontend | grep -c "Up" || echo "0")

if [ "$BACKEND_RUNNING" != "1" ] || [ "$FRONTEND_RUNNING" != "1" ]; then
    echo_error "服务启动失败，查看日志："
    docker-compose logs
    exit 1
fi

# 测试服务
sleep 5
BACKEND_STATUS=$(curl -s -o /dev/null -w "%{http_code}" http://localhost:${BACKEND_PORT}/api/ 2>/dev/null || echo "000")
FRONTEND_STATUS=$(curl -s -o /dev/null -w "%{http_code}" http://localhost:${FRONTEND_PORT}/ 2>/dev/null || echo "000")

# =====================================================
# 6. 输出结果
# =====================================================
SERVER_IP=$(hostname -I | awk '{print $1}')

echo ""
echo "=============================================="
echo "  部署完成!"
echo "=============================================="
echo ""
echo -e "  前端地址: ${BLUE}http://${SERVER_IP}${NC}"
echo -e "  API地址:  ${BLUE}http://${SERVER_IP}:${BACKEND_PORT}${NC}"
echo ""

if [ "$BACKEND_STATUS" = "200" ]; then
    echo_info "后端API: 正常 ✓"
else
    echo_warn "后端API: 状态码 $BACKEND_STATUS"
fi

if [ "$FRONTEND_STATUS" = "200" ]; then
    echo_info "前端页面: 正常 ✓"
else
    echo_warn "前端页面: 状态码 $FRONTEND_STATUS"
fi

echo ""
echo_info "常用管理命令："
echo "  查看日志:    cd $PROJECT_DIR && docker-compose logs -f"
echo "  停止服务:    cd $PROJECT_DIR && docker-compose down"
echo "  重启服务:    cd $PROJECT_DIR && docker-compose restart"
echo "  查看状态:    cd $PROJECT_DIR && docker-compose ps"
echo ""

echo_info "如需配置域名和HTTPS："
echo "  1. 在阿里云DNS添加A记录指向服务器IP"
echo "  2. 安装SSL证书: certbot --nginx -d yourdomain.com"
echo ""