# CFM-WG 部署指南

## 快速开始

### 方式一：Docker 部署（推荐）

```bash
# 1. 上传项目到服务器
scp -r . root@你的服务器IP:/opt/cfm-wg-app

# 2. 执行部署脚本
ssh root@你的服务器IP
cd /opt/cfm-wg-app
bash deploy-docker.sh
```

### 方式二：非 Docker 部署

```bash
# 1. 上传项目
scp -r . root@你的服务器IP:/opt/cfm-wg

# 2. 执行部署脚本
ssh root@你的服务器IP
cd /opt/cfm-wg
bash deploy.sh
```

---

## 阿里云配置步骤

### 1. 开放端口

在 ECS 安全组中开放：
- **80** - HTTP
- **443** - HTTPS（可选）
- **8091** - 后端API

### 2. 配置域名（如需）

1. 在阿里云购买域名
2. 在云解析DNS添加记录：
   - 类型：A
   - 主机：@ 或 www
   - 值：你的服务器IP

3. 配置HTTPS（可选）
   ```bash
   apt install -y certbot python3-certbot-nginx
   certbot --nginx -d yourdomain.com -d www.yourdomain.com
   ```

---

## 管理命令

### Docker 方式
```bash
cd /opt/cfm-wg-app

# 查看状态
docker-compose ps

# 查看日志
docker-compose logs -f

# 重启服务
docker-compose restart

# 停止服务
docker-compose down
```

### 非 Docker 方式
```bash
# 后端
systemctl status cfm-wg-backend
systemctl restart cfm-wg-backend
journalctl -u cfm-wg-backend -f

# Nginx
systemctl status nginx
systemctl restart nginx
```

---

## 常见问题

### Q: 构建太慢怎么办？
A: 脚本已配置国内Docker镜像源，首次构建约需10-15分钟

### Q: 前端无法访问？
A: 检查安全组是否开放80端口，检查nginx是否正常启动

### Q: API返回500错误？
A: 查看日志: `docker-compose logs backend`

### Q: 如何更新版本？
```bash
cd /opt/cfm-wg-app
git pull origin master
docker-compose build
docker-compose up -d
```