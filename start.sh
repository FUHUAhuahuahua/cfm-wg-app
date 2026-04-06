#!/bin/bash
# =====================================================
# CFM-WG 神经网络权重生成系统 - 启动脚本
# 版本: 1.0.0
# 开发日期: 2026年2月
# =====================================================

echo "=============================================="
echo "  CFM-WG 神经网络权重生成系统"
echo "  版本 1.0.0"
echo "=============================================="

# 检查 Python 环境
check_python() {
    if command -v python3 &> /dev/null; then
        PYTHON=python3
    elif command -v python &> /dev/null; then
        PYTHON=python
    else
        echo "错误: 未找到 Python，请先安装 Python 3.8+"
        exit 1
    fi
    
    echo "Python 路径: $(which $PYTHON)"
    echo "Python 版本: $($PYTHON --version)"
}

# 检查 Node.js 环境
check_node() {
    if command -v node &> /dev/null; then
        echo "Node.js 版本: $(node --version)"
    else
        echo "警告: 未找到 Node.js，前端将无法启动"
    fi
}

# 安装后端依赖
install_backend() {
    echo ""
    echo ">>> 安装后端依赖..."
    cd backend
    $PYTHON -m pip install -r requirements.txt
    cd ..
}

# 安装前端依赖
install_frontend() {
    echo ""
    echo ">>> 安装前端依赖..."
    cd frontend
    npm install
    cd ..
}

# 启动后端服务
start_backend() {
    echo ""
    echo ">>> 启动后端服务 (端口 8000)..."
    cd backend
    $PYTHON -m uvicorn app:app --host 0.0.0.0 --port 8000 --reload &
    BACKEND_PID=$!
    cd ..
    echo "后端 PID: $BACKEND_PID"
}

# 启动前端服务
start_frontend() {
    echo ""
    echo ">>> 启动前端服务 (端口 3000)..."
    cd frontend
    npm start &
    FRONTEND_PID=$!
    cd ..
    echo "前端 PID: $FRONTEND_PID"
}

# 主流程
main() {
    check_python
    check_node
    
    case "$1" in
        install)
            install_backend
            install_frontend
            echo ""
            echo "依赖安装完成!"
            ;;
        backend)
            start_backend
            echo ""
            echo "后端已启动: http://localhost:8000"
            echo "API 文档: http://localhost:8000/docs"
            wait
            ;;
        frontend)
            start_frontend
            echo ""
            echo "前端已启动: http://localhost:3000"
            wait
            ;;
        start|"")
            start_backend
            sleep 3
            start_frontend
            echo ""
            echo "=============================================="
            echo "  系统已启动!"
            echo "  前端地址: http://localhost:3000"
            echo "  后端地址: http://localhost:8000"
            echo "  API文档:  http://localhost:8000/docs"
            echo "=============================================="
            echo "按 Ctrl+C 停止所有服务"
            wait
            ;;
        stop)
            echo ">>> 停止所有服务..."
            pkill -f "uvicorn app:app"
            pkill -f "react-scripts start"
            echo "服务已停止"
            ;;
        *)
            echo "用法: $0 {install|start|backend|frontend|stop}"
            echo ""
            echo "  install  - 安装所有依赖"
            echo "  start    - 启动前后端服务"
            echo "  backend  - 仅启动后端"
            echo "  frontend - 仅启动前端"
            echo "  stop     - 停止所有服务"
            exit 1
            ;;
    esac
}

main "$@"
