/**
 * CFM-WG 神经网络权重生成系统 v3.0
 * 台下演示极致版 — 大字体 · 强动效 · 震撼视觉
 */

import React, { useState, useEffect, useRef, useCallback } from 'react';

const API_BASE_URL = window.location.hostname === 'localhost'
  ? 'http://localhost:8091/api'
  : '/api';

// ─── Design constants ───
const V = {
  bgVoid: '#020209',
  bgDeep: '#05051a',
  bgSurface: '#080820',
  bgCard: 'rgba(8,8,32,0.88)',
  borderMid: 'rgba(77,127,255,0.4)',
  borderHot: 'rgba(0,245,255,0.7)',
  textWhite: '#ffffff',
  textBright: '#ddeeff',
  textMid: '#7090b0',
  textDim: '#3a5070',
  cyan: '#00f5ff',
  blue: '#4d7fff',
  purple: '#b060ff',
  green: '#00ff88',
  amber: '#ffcc00',
  red: '#ff3366',
  HUD: "'Orbitron', monospace",
  BODY: "'Rajdhani', sans-serif",
  MONO: "'Share Tech Mono', monospace",
};

// ─── API ───
async function apiRequest(endpoint, options = {}) {
  const url = `${API_BASE_URL}${endpoint}`;
  const config = { ...options, headers: { 'Content-Type': 'application/json', ...options.headers } };
  const response = await fetch(url, config);
  if (!response.ok) {
    const data = await response.json().catch(() => ({}));
    throw new Error(data.detail || `请求失败: ${response.status}`);
  }
  return response.json();
}

function formatDateTime(s) { return s ? new Date(s).toLocaleString('zh-CN') : '-'; }

const STATUS_LABEL = { pending: '等待中', running: '运行中', completed: '已完成', failed: '失败' };
const STATUS_CLASS = { pending: 'badge badge-pending', running: 'badge badge-running', completed: 'badge badge-completed', failed: 'badge badge-failed' };

// ─── Shared UI atoms ───

function Panel({ children, style = {}, glow = false, className = '' }) {
  return (
    <div className={`panel ${glow ? 'panel-glow' : ''} ${className}`} style={style}>
      <div className="scan-line" />
      {children}
    </div>
  );
}

function NeonBtn({ children, onClick, disabled, style = {}, variant = 'outline', type = 'button' }) {
  return (
    <button
      type={type}
      className={`neon-btn ${variant === 'solid' ? 'neon-btn-primary' : ''}`}
      style={style}
      onClick={onClick}
      disabled={disabled}
    >
      {children}
    </button>
  );
}

function CyberInput({ value, onChange, onKeyDown, placeholder, type = 'text', disabled, autoFocus, style = {} }) {
  return (
    <input
      className="cyber-input"
      type={type}
      value={value}
      onChange={onChange}
      onKeyDown={onKeyDown}
      placeholder={placeholder}
      disabled={disabled}
      autoFocus={autoFocus}
      style={style}
    />
  );
}

function CyberSelect({ value, onChange, children, style = {} }) {
  return (
    <select className="cyber-input" style={{ cursor: 'pointer', ...style }} value={value} onChange={onChange}>
      {children}
    </select>
  );
}

function SectionHead({ children }) {
  return (
    <div className="section-head">
      <div className="section-head-bar" />
      <h2 className="section-head-title">{children}</h2>
    </div>
  );
}

function CyberLabel({ children }) {
  return <label className="cyber-label">{children}</label>;
}

function ProgressBar({ value = 0 }) {
  return (
    <div className="prog-track">
      <div className="prog-fill" style={{ width: `${value}%` }} />
    </div>
  );
}

// ─── Particle Background ───

function ParticleBG({ count = 80 }) {
  const ref = useRef(null);
  useEffect(() => {
    const c = ref.current;
    if (!c) return;
    const ctx = c.getContext('2d');
    let W, H, raf;
    const resize = () => { W = c.width = window.innerWidth; H = c.height = window.innerHeight; };
    resize();
    window.addEventListener('resize', resize);

    const pts = Array.from({ length: count }, () => ({
      x: Math.random() * 2000, y: Math.random() * 1200,
      vx: (Math.random() - 0.5) * 0.4, vy: (Math.random() - 0.5) * 0.4,
      r: Math.random() * 2 + 0.5,
      hue: Math.random() > 0.5 ? '77,127,255' : '0,245,255',
      a: Math.random() * 0.5 + 0.1,
    }));

    function draw() {
      ctx.clearRect(0, 0, W, H);
      for (let i = 0; i < pts.length; i++) {
        for (let j = i + 1; j < pts.length; j++) {
          const dx = pts[i].x - pts[j].x, dy = pts[i].y - pts[j].y;
          const d = Math.sqrt(dx * dx + dy * dy);
          if (d < 140) {
            ctx.beginPath();
            ctx.strokeStyle = `rgba(77,127,255,${0.18 * (1 - d / 140)})`;
            ctx.lineWidth = 0.8;
            ctx.moveTo(pts[i].x, pts[i].y);
            ctx.lineTo(pts[j].x, pts[j].y);
            ctx.stroke();
          }
        }
      }
      pts.forEach(p => {
        // Outer glow
        const g = ctx.createRadialGradient(p.x, p.y, 0, p.x, p.y, p.r * 5);
        g.addColorStop(0, `rgba(${p.hue},${p.a * 0.8})`);
        g.addColorStop(1, 'transparent');
        ctx.beginPath(); ctx.arc(p.x, p.y, p.r * 5, 0, Math.PI * 2);
        ctx.fillStyle = g; ctx.fill();
        // Core
        ctx.beginPath(); ctx.arc(p.x, p.y, p.r, 0, Math.PI * 2);
        ctx.fillStyle = `rgba(${p.hue},${p.a})`;
        ctx.fill();
        p.x += p.vx; p.y += p.vy;
        if (p.x < 0) p.x = W; if (p.x > W) p.x = 0;
        if (p.y < 0) p.y = H; if (p.y > H) p.y = 0;
      });
      raf = requestAnimationFrame(draw);
    }
    draw();
    return () => { cancelAnimationFrame(raf); window.removeEventListener('resize', resize); };
  }, [count]);
  return <canvas ref={ref} style={{ position: 'absolute', inset: 0, pointerEvents: 'none', zIndex: 0 }} />;
}

// ─── Hex Grid Background ───

function HexGrid() {
  return (
    <div style={{
      position: 'absolute', inset: 0, overflow: 'hidden',
      opacity: 0.06, pointerEvents: 'none', zIndex: 0,
    }}>
      <svg width="100%" height="100%" xmlns="http://www.w3.org/2000/svg">
        <defs>
          <pattern id="hex" width="56" height="97" patternUnits="userSpaceOnUse" patternTransform="scale(1.4)">
            <polygon points="28,1 54,15 54,43 28,57 2,43 2,15" fill="none" stroke="#4d7fff" strokeWidth="0.6" />
            <polygon points="28,49 54,63 54,91 28,105 2,91 2,63" fill="none" stroke="#4d7fff" strokeWidth="0.6" />
            <polygon points="56,25 82,39 82,67 56,81 30,67 30,39" fill="none" stroke="#4d7fff" strokeWidth="0.6" />
          </pattern>
        </defs>
        <rect width="100%" height="100%" fill="url(#hex)" />
      </svg>
    </div>
  );
}

// ─── AUTH PAGE (Login + Register) ───

function AuthPage({ onLogin }) {
  const [tab, setTab] = useState('login'); // 'login' | 'register'
  const [username, setUsername] = useState('');
  const [password, setPassword] = useState('');
  const [confirmPassword, setConfirmPassword] = useState('');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');
  const [success, setSuccess] = useState('');
  const [tick, setTick] = useState(0);

  useEffect(() => {
    const t = setInterval(() => setTick(n => n + 1), 80);
    return () => clearInterval(t);
  }, []);

  // Clear messages on tab switch
  const switchTab = (t) => { setTab(t); setError(''); setSuccess(''); setUsername(''); setPassword(''); setConfirmPassword(''); };

  async function handleLogin() {
    if (!username || !password) { setError('请输入用户名和密码'); return; }
    setLoading(true); setError('');
    try {
      const data = await apiRequest('/login', { method: 'POST', body: JSON.stringify({ username, password }) });
      if (data.success) onLogin({ username: data.username, role: data.role, token: data.token });
      else setError(data.message || '登录失败');
    } catch (err) { setError(err.message || '网络错误'); }
    finally { setLoading(false); }
  }

  async function handleRegister() {
    if (!username || !password || !confirmPassword) { setError('请填写所有字段'); return; }
    if (password !== confirmPassword) { setError('两次密码不一致'); return; }
    setLoading(true); setError('');
    try {
      const data = await apiRequest('/register', {
        method: 'POST',
        body: JSON.stringify({ username, password, confirm_password: confirmPassword }),
      });
      if (data.success) {
        setSuccess(data.message || '注册成功，请登录');
        setTimeout(() => switchTab('login'), 1200);
      } else {
        setError(data.message || '注册失败');
      }
    } catch (err) { setError(err.message || '网络错误'); }
    finally { setLoading(false); }
  }

  const hexStr = String(tick * 7 + 0x4000).toString(16).toUpperCase().padStart(4, '0');
  const isLogin = tab === 'login';

  const TAB_STYLE = (active) => ({
    flex: 1, padding: '10px', cursor: 'pointer',
    fontFamily: V.MONO, fontSize: 14, letterSpacing: 2,
    background: active ? 'rgba(0,245,255,0.1)' : 'transparent',
    color: active ? V.cyan : V.textDim,
    border: 'none',
    borderBottom: active ? `2px solid ${V.cyan}` : '2px solid transparent',
    transition: 'all 0.2s',
    textShadow: active ? `0 0 10px ${V.cyan}` : 'none',
  });

  return (
    <div style={{
      minHeight: '100vh', display: 'flex', justifyContent: 'center', alignItems: 'center',
      background: 'radial-gradient(ellipse 80% 80% at 50% 50%, #070730 0%, #020209 70%)',
      position: 'relative', overflow: 'hidden',
    }}>
      <HexGrid />
      <ParticleBG count={60} />

      <div style={{
        position: 'absolute', top: '20%', left: '20%', width: 400, height: 400, borderRadius: '50%',
        background: 'radial-gradient(circle, rgba(77,127,255,0.12) 0%, transparent 70%)', pointerEvents: 'none', zIndex: 1
      }} />
      <div style={{
        position: 'absolute', bottom: '20%', right: '20%', width: 500, height: 500, borderRadius: '50%',
        background: 'radial-gradient(circle, rgba(176,96,255,0.1) 0%, transparent 70%)', pointerEvents: 'none', zIndex: 1
      }} />

      <div style={{ width: '100%', maxWidth: 480, padding: '0 24px', position: 'relative', zIndex: 2 }}>

        {/* Logo */}
        <div className="u-up" style={{ textAlign: 'center', marginBottom: 40 }}>
          <div className="u-float" style={{ fontSize: 72, display: 'inline-block', filter: 'drop-shadow(0 0 30px rgba(0,245,255,0.7))' }}>🧠</div>
          <div style={{
            fontFamily: V.HUD, fontSize: 48, fontWeight: 900, letterSpacing: 8,
            background: 'linear-gradient(135deg, #4d7fff 0%, #00f5ff 50%, #b060ff 100%)',
            WebkitBackgroundClip: 'text', WebkitTextFillColor: 'transparent', backgroundClip: 'text',
            margin: '10px 0 6px', filter: 'drop-shadow(0 0 20px rgba(0,245,255,0.5))',
          }} className="u-flicker">CFM-WG</div>
          <div style={{ fontFamily: V.MONO, fontSize: 14, color: V.textMid, letterSpacing: 3 }}>
            NEURAL WEIGHT GENERATION SYSTEM v3.0
          </div>
          <div style={{ fontFamily: V.MONO, fontSize: 12, color: V.cyan, opacity: 0.5, marginTop: 8, letterSpacing: 2 }}>
            SYS:0x{hexStr} · INIT_SEQUENCE_OK · READY
          </div>
        </div>

        {/* Auth card */}
        <div className="u-up panel bracket" style={{
          background: 'rgba(5,5,25,0.92)',
          border: `1.5px solid rgba(77,127,255,0.5)`,
          borderRadius: 20,
          boxShadow: '0 0 60px rgba(77,127,255,0.2), 0 40px 80px rgba(0,0,0,0.7), inset 0 1px 0 rgba(255,255,255,0.05)',
          animationDelay: '0.15s', overflow: 'hidden',
        }}>
          <div className="scan-line" />

          {/* Tabs */}
          <div style={{ display: 'flex', borderBottom: '1px solid rgba(77,127,255,0.2)' }}>
            <button style={TAB_STYLE(isLogin)} onClick={() => switchTab('login')}>LOGIN</button>
            <button style={TAB_STYLE(!isLogin)} onClick={() => switchTab('register')}>REGISTER</button>
          </div>

          <div style={{ padding: '32px 36px' }}>
            {/* Alert messages */}
            {error && (
              <div style={{
                padding: '12px 18px', marginBottom: 20,
                background: 'rgba(255,51,102,0.1)', color: V.red,
                border: '1px solid rgba(255,51,102,0.35)', borderRadius: 10,
                fontFamily: V.MONO, fontSize: 14, letterSpacing: 1,
              }}>⚠ {error}</div>
            )}
            {success && (
              <div style={{
                padding: '12px 18px', marginBottom: 20,
                background: 'rgba(0,255,136,0.08)', color: V.green,
                border: '1px solid rgba(0,255,136,0.35)', borderRadius: 10,
                fontFamily: V.MONO, fontSize: 14, letterSpacing: 1,
              }}>✓ {success}</div>
            )}

            {/* Fields */}
            <div style={{ marginBottom: 18 }}>
              <CyberLabel>用户名 / USERNAME</CyberLabel>
              <CyberInput value={username}
                onChange={e => setUsername(e.target.value)}
                onKeyDown={e => e.key === 'Enter' && (isLogin ? handleLogin() : handleRegister())}
                placeholder="enter username..." autoFocus />
            </div>
            <div style={{ marginBottom: isLogin ? 32 : 18 }}>
              <CyberLabel>密码 / PASSWORD</CyberLabel>
              <CyberInput type="password" value={password}
                onChange={e => setPassword(e.target.value)}
                onKeyDown={e => e.key === 'Enter' && (isLogin ? handleLogin() : handleRegister())}
                placeholder="enter password..." />
            </div>
            {!isLogin && (
              <div style={{ marginBottom: 32 }}>
                <CyberLabel>确认密码 / CONFIRM PASSWORD</CyberLabel>
                <CyberInput type="password" value={confirmPassword}
                  onChange={e => setConfirmPassword(e.target.value)}
                  onKeyDown={e => e.key === 'Enter' && handleRegister()}
                  placeholder="confirm password..." />
              </div>
            )}

            <NeonBtn variant="solid"
              onClick={isLogin ? handleLogin : handleRegister}
              disabled={loading}
              style={{ width: '100%', padding: '18px', fontSize: 18, letterSpacing: 4, marginTop: isLogin ? 0 : 0 }}>
              {loading
                ? <span style={{ display: 'flex', alignItems: 'center', justifyContent: 'center', gap: 10 }}>
                  <span style={{ display: 'inline-block', width: 16, height: 16, border: '2px solid rgba(255,255,255,0.3)', borderTopColor: 'white', borderRadius: '50%', animation: 'orbit 0.8s linear infinite' }} />
                  {isLogin ? 'CONNECTING' : 'REGISTERING'}
                </span>
                : (isLogin ? 'ACCESS SYSTEM' : 'CREATE ACCOUNT')}
            </NeonBtn>

            {isLogin && (
              <div style={{ textAlign: 'center', marginTop: 16, fontFamily: V.MONO, fontSize: 13, color: V.textDim, letterSpacing: 1 }}>
                DEFAULT → admin / admin
              </div>
            )}
            {!isLogin && (
              <div style={{ textAlign: 'center', marginTop: 16, fontFamily: V.MONO, fontSize: 13, color: V.textDim, letterSpacing: 1 }}>
                已有账户？<span style={{ color: V.cyan, cursor: 'pointer' }} onClick={() => switchTab('login')}>LOGIN</span>
              </div>
            )}
          </div>
        </div>

        <div style={{ textAlign: 'center', marginTop: 24, fontFamily: V.MONO, fontSize: 12, color: V.textDim, letterSpacing: 1 }}>
          © 2026 CFM-WG · CONDITIONAL FLOW MATCHING FOR WEIGHT GENERATION
        </div>
      </div>
    </div>
  );
}

// ─── NAVBAR ───

function Navbar({ currentPage, onNavigate, user, onLogout, runningTasks }) {
  const pages = [
    { id: 'dashboard', label: '仪表盘' },
    { id: 'assistant', label: 'AI 助手' },
    { id: 'modelzoo', label: 'Model Zoo' },
    { id: 'training', label: '训练' },
    { id: 'models', label: '流模型' },
    { id: 'generation', label: '生成' },
    { id: 'evaluation', label: '评估' },
  ];

  // runningTasks: array of {type, taskId} for active backend tasks
  const hasRunning = runningTasks && runningTasks.length > 0;

  return (
    <>
      <nav style={{
        display: 'flex', alignItems: 'center', height: 70,
        padding: '0 28px',
        background: 'rgba(2,2,9,0.96)',
        borderBottom: '1px solid rgba(77,127,255,0.25)',
        backdropFilter: 'blur(24px)',
        boxShadow: '0 1px 0 rgba(0,245,255,0.15), 0 4px 30px rgba(0,0,0,0.8)',
        position: 'sticky', top: 0, zIndex: 100,
      }}>
        {/* Logo */}
        <div style={{ display: 'flex', alignItems: 'center', gap: 12, marginRight: 36 }}>
          <span style={{ fontSize: 26, filter: 'drop-shadow(0 0 12px rgba(0,245,255,0.8))' }}>🧠</span>
          <div>
            <div style={{
              fontFamily: V.HUD, fontSize: 18, fontWeight: 800, letterSpacing: 4,
              background: 'linear-gradient(135deg, #4d7fff, #00f5ff)',
              WebkitBackgroundClip: 'text', WebkitTextFillColor: 'transparent', backgroundClip: 'text',
            }}>CFM-WG</div>
            <div style={{ fontFamily: V.MONO, fontSize: 11, color: V.textDim, letterSpacing: 2, marginTop: -2 }}>SYS v3.0</div>
          </div>
        </div>

        {/* Divider */}
        <div style={{ width: 1, height: 36, background: 'rgba(77,127,255,0.25)', marginRight: 20 }} />

        {/* Nav tabs */}
        <div style={{ display: 'flex', gap: 4, flex: 1 }}>
          {pages.map(p => {
            const active = currentPage === p.id;
            return (
              <button key={p.id} onClick={() => onNavigate(p.id)} style={{
                padding: '8px 18px',
                background: active ? 'rgba(0,245,255,0.1)' : 'transparent',
                color: active ? V.cyan : V.textMid,
                border: active ? `1px solid rgba(0,245,255,0.4)` : '1px solid transparent',
                borderRadius: 8, cursor: 'pointer', fontFamily: V.BODY,
                fontSize: 17, fontWeight: active ? 700 : 500,
                letterSpacing: 0.5, transition: 'all 0.2s ease',
                boxShadow: active ? '0 0 20px rgba(0,245,255,0.2), inset 0 0 10px rgba(0,245,255,0.05)' : 'none',
                textShadow: active ? `0 0 12px ${V.cyan}` : 'none',
              }}>
                {active && <span style={{ fontFamily: V.MONO, fontSize: 11, color: V.cyan, marginRight: 6, opacity: 0.8 }}>[</span>}
                {p.label}
                {active && <span style={{ fontFamily: V.MONO, fontSize: 11, color: V.cyan, marginLeft: 6, opacity: 0.8 }}>]</span>}
              </button>
            );
          })}
        </div>

        {/* User info */}
        <div style={{ display: 'flex', alignItems: 'center', gap: 14 }}>
          <div style={{ textAlign: 'right' }}>
            <div style={{ fontFamily: V.HUD, fontSize: 14, color: V.cyan, letterSpacing: 2 }}>{user?.username?.toUpperCase()}</div>
            <div style={{ fontFamily: V.MONO, fontSize: 11, color: V.textDim, letterSpacing: 1 }}>AUTHENTICATED</div>
          </div>
          <button onClick={onLogout} style={{
            padding: '8px 16px',
            background: 'rgba(255,51,102,0.1)', color: V.red,
            border: '1px solid rgba(255,51,102,0.3)',
            borderRadius: 8, cursor: 'pointer',
            fontFamily: V.MONO, fontSize: 14, letterSpacing: 2,
            transition: 'all 0.2s ease',
          }}>LOGOUT</button>
        </div>
      </nav>

      {/* Persistent running-task banner */}
      {hasRunning && (
        <div style={{
          background: 'rgba(0,245,255,0.06)',
          borderBottom: '1px solid rgba(0,245,255,0.25)',
          padding: '7px 28px',
          display: 'flex', alignItems: 'center', gap: 16,
          fontFamily: V.MONO, fontSize: 13,
          position: 'sticky', top: 70, zIndex: 99,
        }}>
          <span style={{
            display: 'inline-block', width: 8, height: 8, borderRadius: '50%',
            background: V.cyan, boxShadow: `0 0 8px ${V.cyan}`, animation: 'blink 1s infinite'
          }} />
          <span style={{ color: V.cyan, letterSpacing: 1 }}>BACKGROUND TASK RUNNING:</span>
          {runningTasks.map((t, i) => (
            <span key={i} style={{
              padding: '3px 10px', borderRadius: 20,
              background: 'rgba(0,245,255,0.1)', border: '1px solid rgba(0,245,255,0.3)',
              color: V.textBright, letterSpacing: 1,
            }}>{t.type.toUpperCase()} · {t.taskId}</span>
          ))}
          <span style={{ color: V.textDim, marginLeft: 4 }}>// 导航不会中断任务</span>
        </div>
      )}
      <style>{`@keyframes blink{0%,100%{opacity:1}50%{opacity:0.3}}`}</style>
    </>
  );
}

// ─── DASHBOARD ───

function DashboardPage() {
  const [health, setHealth] = useState(null);
  useEffect(() => { apiRequest('/health').then(setHealth).catch(() => { }); }, []);

  return (
    <div style={{ padding: '36px', minHeight: 'calc(100vh - 70px)', background: V.bgVoid, position: 'relative', overflow: 'hidden' }}>
      <HexGrid />
      <div style={{ position: 'relative', zIndex: 1 }}>
        <SectionHead>◈  SYSTEM DASHBOARD</SectionHead>

        {/* Stat cards */}
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(4,1fr)', gap: 18, marginBottom: 32 }}>
          <StatCard title="SYSTEM STATUS" value={health ? 'ONLINE' : '...'} color={V.green} icon="◉" sub="ALL SYSTEMS GO" />
          <StatCard title="COMPUTE DEVICE" value={health?.device || '---'} color={V.blue} icon="⬡" sub="ACTIVE NODE" />
          <StatCard title="GPU BACKEND" value={health?.cuda_available ? health.cuda_device : 'CPU'} color={V.amber} icon="⚡" sub={health?.cuda_available ? 'CUDA ENABLED' : 'CPU MODE'} />
          <StatCard title="BUILD VERSION" value="v3.0.0" color={V.purple} icon="◈" sub="STAGE BUILD" />
        </div>

        {/* Quick start */}
        <Panel style={{ padding: 28 }}>
          <div style={{
            fontFamily: V.HUD, fontSize: 18, color: V.cyan, letterSpacing: 3, marginBottom: 18,
            textShadow: `0 0 12px ${V.cyan}`
          }}>
            // QUICK_START_GUIDE
          </div>
          <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
            {[
              ['01', V.cyan, '使用 AI 助手输入自然语言指令 → 系统自动完成全流程'],
              ['02', V.blue, '手动流程: 创建 Model Zoo → 上传基础模型权重集合'],
              ['03', V.purple, '配置流匹配训练参数 → 启动训练 → 等待收敛'],
              ['04', V.green, '选择检查点 → 生成新权重 → 评估准确率分布'],
            ].map(([num, col, text]) => (
              <div key={num} style={{
                display: 'flex', alignItems: 'center', gap: 20, padding: '14px 18px',
                background: 'rgba(255,255,255,0.025)', borderRadius: 10, border: `1px solid rgba(255,255,255,0.05)`
              }}>
                <span style={{
                  fontFamily: V.HUD, fontSize: 22, color: col, minWidth: 36,
                  textShadow: `0 0 16px ${col}`, fontWeight: 800
                }}>{num}</span>
                <span style={{ fontFamily: V.BODY, fontSize: 18, color: V.textBright, fontWeight: 500 }}>{text}</span>
              </div>
            ))}
          </div>
        </Panel>
      </div>
    </div>
  );
}

function StatCard({ title, value, color, icon, sub }) {
  return (
    <div className="u-up panel bracket" style={{ padding: 26, position: 'relative' }}>
      {/* BG glow */}
      <div style={{
        position: 'absolute', top: 0, right: 0, width: 100, height: 100, borderRadius: '50%',
        background: `radial-gradient(circle, ${color}18 0%, transparent 70%)`, pointerEvents: 'none'
      }} />
      <div style={{
        fontFamily: V.MONO, fontSize: 13, color: V.textDim, letterSpacing: 2,
        textTransform: 'uppercase', marginBottom: 14
      }}>{title}</div>
      <div style={{ display: 'flex', alignItems: 'center', gap: 12, marginBottom: 8 }}>
        <span style={{ fontSize: 32, color, filter: `drop-shadow(0 0 12px ${color})` }}>{icon}</span>
        <span style={{
          fontFamily: V.HUD, fontSize: 26, fontWeight: 800, color,
          textShadow: `0 0 20px ${color}, 0 0 40px ${color}66`,
          letterSpacing: 2,
        }}>{value}</span>
      </div>
      <div style={{ fontFamily: V.MONO, fontSize: 12, color: `${color}99`, letterSpacing: 2 }}>{sub}</div>
    </div>
  );
}

// ─── INLINE TASK PROGRESS (for AI assistant tool cards) ───

function InlineTaskProgress({ taskId }) {
  const [task, setTask] = useState(null);

  useEffect(() => {
    if (!taskId) return;
    let cancelled = false;
    const poll = async () => {
      try {
        const data = await apiRequest('/tasks?limit=50');
        const found = (data.tasks || []).find(t => t.task_id === taskId);
        if (!cancelled && found) setTask(found);
      } catch { }
    };
    poll();
    const iv = setInterval(poll, 2000);
    return () => { cancelled = true; clearInterval(iv); };
  }, [taskId]);

  if (!task) return (
    <div style={{
      marginTop: 10, padding: '10px 14px',
      background: 'rgba(0,245,255,0.04)', border: '1px solid rgba(0,245,255,0.2)',
      borderRadius: 10, fontFamily: V.MONO, fontSize: 12, color: V.textDim, letterSpacing: 1,
      display: 'flex', alignItems: 'center', gap: 10,
    }}>
      <span style={{ display: 'inline-block', width: 8, height: 8, borderRadius: '50%', background: V.cyan, animation: 'blink 0.8s infinite' }} />
      TASK {taskId} · FETCHING STATUS...
    </div>
  );

  // Determine task type for metric display
  const taskType = task.task_type === 'training' ? 'training'
    : task.task_type === 'generation' ? 'generation'
      : task.task_type === 'model_zoo_generation' ? 'model_zoo'
        : 'other';

  return (
    <div style={{ marginTop: 10 }}>
      <TaskProgressCard task={task} taskType={taskType} showDownload={false} />
    </div>
  );
}

// ─── AI ASSISTANT ───

const CHAT_STORAGE_KEY = 'cfm_chat_sessions';
function _loadSessions() { try { return JSON.parse(localStorage.getItem(CHAT_STORAGE_KEY) || '[]'); } catch { return []; } }
function _saveSessions(s) { try { localStorage.setItem(CHAT_STORAGE_KEY, JSON.stringify(s.slice(0, 50))); } catch { } }
function _sessionTitle(msgs) { const f = msgs.find(m => m.role === 'user'); return f ? f.content.slice(0, 32) + (f.content.length > 32 ? '…' : '') : '新对话'; }

function AssistantPage() {
  const [sessions, setSessions] = useState(() => _loadSessions());
  const [currentId, setCurrentId] = useState(null);
  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState('');
  const [streaming, setStreaming] = useState(false);
  const endRef = useRef(null);
  const currentIdRef = useRef(null);

  useEffect(() => { endRef.current?.scrollIntoView({ behavior: 'smooth' }); }, [messages]);

  // Auto-save current session on every message change
  useEffect(() => {
    if (messages.length === 0) return;
    let id = currentIdRef.current;
    if (!id) { id = 'sess_' + Date.now(); currentIdRef.current = id; setCurrentId(id); }
    setSessions(prev => {
      const updated = { id, title: _sessionTitle(messages), updatedAt: new Date().toISOString(), messages };
      const next = [updated, ...prev.filter(s => s.id !== id)];
      _saveSessions(next);
      return next;
    });
  }, [messages]); // eslint-disable-line

  function newChat() { currentIdRef.current = null; setCurrentId(null); setMessages([]); setInput(''); }
  function loadSession(s) { currentIdRef.current = s.id; setCurrentId(s.id); setMessages(s.messages); setInput(''); }
  function deleteSession(id, e) {
    e.stopPropagation();
    setSessions(prev => { const next = prev.filter(s => s.id !== id); _saveSessions(next); return next; });
    if (currentIdRef.current === id) newChat();
  }

  const TOOLS = {
    download_dataset: '↓  DOWNLOAD_DATASET', generate_model_zoo: '⬡  GENERATE_MODEL_ZOO',
    train_flow_matching: '⟳  TRAIN_FLOW_MATCHING', generate_models: '✦  GENERATE_MODELS',
    evaluate_models: '◉  EVALUATE_MODELS', list_model_zoos: '≡  LIST_MODEL_ZOOS',
    list_checkpoints: '≡  LIST_CHECKPOINTS', get_system_status: '◈  SYSTEM_STATUS', get_task_status: '⧗  TASK_STATUS',
  };

  const send = useCallback(async () => {
    if (!input.trim() || streaming) return;
    const userMsg = { role: 'user', content: input.trim() };
    const history = messages.filter(m => m.role === 'user' || m.role === 'assistant').map(m => ({ role: m.role, content: m.content }));
    setMessages(p => [...p, userMsg, { role: 'assistant', content: '', tools: [], isStreaming: true }]);
    setInput(''); setStreaming(true);
    try {
      const resp = await fetch(`${API_BASE_URL}/llm/chat`, {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ message: userMsg.content, history }),
      });
      const reader = resp.body.getReader(), dec = new TextDecoder();
      let buf = '';
      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buf += dec.decode(value, { stream: true });
        const lines = buf.split('\n'); buf = lines.pop() || '';
        for (const line of lines) {
          if (!line.startsWith('data: ') || line.trim() === 'data: [DONE]') continue;
          try {
            const ck = JSON.parse(line.slice(6));
            setMessages(p => {
              const ms = [...p]; const last = { ...ms[ms.length - 1] };
              if (ck.type === 'content') last.content += ck.content;
              else if (ck.type === 'tool_start') last.tools = [...(last.tools || []), { name: ck.name, args: ck.args, status: 'running', result: null }];
              else if (ck.type === 'tool_result') {
                let extractedTaskId = null;
                try { const parsed = JSON.parse(ck.result); if (parsed.task_id) extractedTaskId = parsed.task_id; } catch { }
                last.tools = (last.tools || []).map(t => t.name === ck.name && t.status === 'running' ? { ...t, status: 'done', result: ck.result, taskId: extractedTaskId } : t);
              }
              else if (ck.type === 'error') last.content += `\n\n⚠ ${ck.content}`;
              ms[ms.length - 1] = last; return ms;
            });
          } catch { }
        }
      }
    } catch (err) {
      setMessages(p => { const ms = [...p]; const last = { ...ms[ms.length - 1] }; last.content += `\n\n⚠ ${err.message}`; ms[ms.length - 1] = last; return ms; });
    } finally {
      setStreaming(false);
      setMessages(p => { const ms = [...p]; const last = { ...ms[ms.length - 1] }; last.isStreaming = false; ms[ms.length - 1] = last; return ms; });
    }
  }, [input, streaming, messages]);

  const HINTS = ['我想生成 MNIST 上的 MLP 模型', '查看系统状态和已有数据', '帮我训练一个 Fashion-MNIST 模型'];

  return (
    <div style={{ display: 'flex', height: 'calc(100vh - 70px)', background: V.bgVoid }}>

      {/* ── History Sidebar ── */}
      <div style={{
        width: 260, flexShrink: 0, borderRight: `1px solid rgba(77,127,255,0.2)`,
        background: 'rgba(3,3,16,0.97)', display: 'flex', flexDirection: 'column',
      }}>
        <div style={{ padding: '16px 12px 12px', borderBottom: '1px solid rgba(77,127,255,0.12)' }}>
          <div style={{ fontFamily: V.MONO, fontSize: 10, color: V.textDim, letterSpacing: 2, marginBottom: 10 }}>// CHAT_HISTORY</div>
          <button onClick={newChat} style={{
            width: '100%', padding: '9px', background: 'rgba(0,245,255,0.08)',
            border: `1px solid rgba(0,245,255,0.3)`, borderRadius: 8, cursor: 'pointer',
            fontFamily: V.MONO, fontSize: 12, color: V.cyan, letterSpacing: 2,
          }}>+ NEW CHAT</button>
        </div>
        <div style={{ flex: 1, overflow: 'auto', padding: '6px 6px' }}>
          {sessions.length === 0 && (
            <div style={{ padding: '32px 10px', textAlign: 'center', fontFamily: V.MONO, fontSize: 11, color: V.textDim }}>暂无历史记录</div>
          )}
          {sessions.map(s => (
            <div key={s.id} onClick={() => loadSession(s)} style={{
              padding: '9px 10px', marginBottom: 3, borderRadius: 7, cursor: 'pointer',
              background: s.id === currentId ? 'rgba(0,245,255,0.1)' : 'transparent',
              border: `1px solid ${s.id === currentId ? 'rgba(0,245,255,0.3)' : 'transparent'}`,
              transition: 'all 0.15s', display: 'flex', alignItems: 'flex-start', gap: 7,
            }}
              onMouseEnter={e => { if (s.id !== currentId) e.currentTarget.style.background = 'rgba(77,127,255,0.07)'; }}
              onMouseLeave={e => { if (s.id !== currentId) e.currentTarget.style.background = 'transparent'; }}
            >
              <span style={{ fontSize: 13, marginTop: 1, opacity: 0.4, flexShrink: 0 }}>◎</span>
              <div style={{ flex: 1, minWidth: 0 }}>
                <div style={{ fontFamily: V.BODY, fontSize: 13, color: s.id === currentId ? V.cyan : V.textBright, fontWeight: 500, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>{s.title}</div>
                <div style={{ fontFamily: V.MONO, fontSize: 10, color: V.textDim, marginTop: 2 }}>{s.messages.length} 条 · {new Date(s.updatedAt).toLocaleDateString('zh-CN')}</div>
              </div>
              <button onClick={e => deleteSession(s.id, e)} style={{ background: 'transparent', border: 'none', cursor: 'pointer', color: V.textDim, fontSize: 13, padding: '1px 3px', flexShrink: 0 }}
                onMouseEnter={e => e.currentTarget.style.color = V.red}
                onMouseLeave={e => e.currentTarget.style.color = V.textDim}
              >✕</button>
            </div>
          ))}
        </div>
      </div>

      {/* ── Main Chat ── */}
      <div style={{ flex: 1, display: 'flex', flexDirection: 'column', overflow: 'hidden' }}>
        <div style={{ padding: '14px 28px', borderBottom: `1px solid rgba(77,127,255,0.2)`, background: 'rgba(5,5,20,0.9)', display: 'flex', alignItems: 'center', gap: 16 }}>
          <div style={{ width: 48, height: 48, borderRadius: '50%', background: `linear-gradient(135deg, ${V.blue}, ${V.purple})`, display: 'flex', alignItems: 'center', justifyContent: 'center', fontSize: 22, boxShadow: `0 0 24px rgba(77,127,255,0.6)` }}>◎</div>
          <div>
            <div style={{ fontFamily: V.HUD, fontSize: 20, fontWeight: 700, color: V.textWhite, letterSpacing: 3 }}>AI AGENT</div>
            <div style={{ fontFamily: V.MONO, fontSize: 13, color: V.green, letterSpacing: 1, textShadow: `0 0 8px ${V.green}` }}>● ONLINE · CFM-WG AUTONOMOUS AGENT · READY</div>
          </div>
          {currentId && <div style={{ marginLeft: 'auto', fontFamily: V.MONO, fontSize: 10, color: V.textDim }}>SESSION: {currentId}</div>}
        </div>

        <div style={{ flex: 1, overflow: 'auto', padding: '24px 28px' }}>
          {messages.length === 0 && (
            <div style={{ textAlign: 'center', padding: '60px 0' }} className="u-fade">
              <div className="u-float" style={{ fontSize: 64, display: 'inline-block', filter: `drop-shadow(0 0 24px ${V.blue})` }}>◎</div>
              <div style={{ fontFamily: V.HUD, fontSize: 22, color: V.textBright, letterSpacing: 3, margin: '16px 0 6px' }}>AGENT READY</div>
              <div style={{ fontFamily: V.MONO, fontSize: 14, color: V.textMid, marginBottom: 32 }}>// AWAITING COMMAND INPUT</div>
              <div style={{ display: 'flex', flexDirection: 'column', gap: 10, alignItems: 'center' }}>
                {HINTS.map(h => (
                  <button key={h} onClick={() => setInput(h)} style={{ padding: '13px 28px', background: 'rgba(77,127,255,0.08)', border: `1px solid rgba(77,127,255,0.3)`, borderRadius: 30, fontSize: 17, cursor: 'pointer', color: V.textBright, fontFamily: V.BODY, fontWeight: 500, transition: 'all 0.2s ease' }}>
                    <span style={{ color: V.cyan, marginRight: 10, fontFamily: V.MONO }}>›</span>{h}
                  </button>
                ))}
              </div>
            </div>
          )}
          {messages.map((msg, i) => (
            <div key={i} className="u-up" style={{ display: 'flex', justifyContent: msg.role === 'user' ? 'flex-end' : 'flex-start', marginBottom: 20, animationDelay: `${i * 0.02}s` }}>
              {msg.role === 'assistant' && (
                <div style={{ width: 38, height: 38, borderRadius: '50%', flexShrink: 0, marginRight: 12, marginTop: 4, background: `linear-gradient(135deg, ${V.blue}, ${V.purple})`, display: 'flex', alignItems: 'center', justifyContent: 'center', fontSize: 16, boxShadow: `0 0 16px rgba(77,127,255,0.6)` }}>◎</div>
              )}
              <div style={{ maxWidth: '70%', padding: '18px 22px', borderRadius: 16, ...(msg.role === 'user' ? { background: `linear-gradient(135deg, ${V.blue}, ${V.purple})`, boxShadow: `0 6px 30px rgba(77,127,255,0.4)`, color: V.textWhite } : { background: 'rgba(10,10,38,0.9)', border: `1px solid rgba(77,127,255,0.25)`, backdropFilter: 'blur(12px)', color: V.textBright }) }}>
                {msg.tools?.length > 0 && (
                  <div style={{ marginBottom: 14 }}>
                    {msg.tools.map((tool, ti) => (
                      <div key={ti} className="u-up" style={{ padding: '12px 16px', marginBottom: 8, borderRadius: 10, background: tool.status === 'done' ? 'rgba(0,255,136,0.06)' : 'rgba(0,245,255,0.06)', border: `1px solid ${tool.status === 'done' ? 'rgba(0,255,136,0.3)' : 'rgba(0,245,255,0.3)'}` }}>
                        <div style={{ fontFamily: V.MONO, fontSize: 14, fontWeight: 600, marginBottom: 6, color: tool.status === 'done' ? V.green : V.cyan, textShadow: `0 0 8px ${tool.status === 'done' ? V.green : V.cyan}`, letterSpacing: 1 }}>
                          {tool.status === 'running' ? <span style={{ animation: 'blink 0.8s infinite', marginRight: 8 }}>▶</span> : <span style={{ marginRight: 8 }}>✓</span>}
                          {TOOLS[tool.name] || tool.name}
                        </div>
                        {tool.args && Object.keys(tool.args).length > 0 && (
                          <div style={{ fontFamily: V.MONO, fontSize: 12, color: V.textDim, marginBottom: 4 }}>
                            {Object.entries(tool.args).map(([k, v]) => (<span key={k} style={{ marginRight: 14 }}><span style={{ color: V.blue }}>{k}</span><span style={{ color: V.textDim }}>=</span><span style={{ color: V.amber }}>{JSON.stringify(v)}</span></span>))}
                          </div>
                        )}
                        {tool.result && (
                          <div>
                            <div style={{ marginTop: 8, padding: '8px 12px', background: 'rgba(0,0,0,0.3)', borderRadius: 8, fontFamily: V.MONO, fontSize: 13, color: V.textMid, maxHeight: 80, overflow: 'auto', whiteSpace: 'pre-wrap' }}>
                              {(() => { try { const r = JSON.parse(tool.result); return r.message || r.error || JSON.stringify(r, null, 2); } catch { return tool.result; } })()}
                            </div>
                            {tool.taskId && <InlineTaskProgress taskId={tool.taskId} />}
                          </div>
                        )}
                      </div>
                    ))}
                  </div>
                )}
                <div style={{ whiteSpace: 'pre-wrap', lineHeight: 1.65, fontSize: 17, fontWeight: 500, fontFamily: V.BODY }}>
                  {msg.content}
                  {msg.isStreaming && <span style={{ display: 'inline-block', width: 10, height: 18, marginLeft: 3, background: V.cyan, verticalAlign: 'middle', animation: 'blink 0.7s infinite', boxShadow: `0 0 10px ${V.cyan}` }} />}
                </div>
              </div>
            </div>
          ))}
          <div ref={endRef} />
        </div>

        <div style={{ padding: '18px 28px', borderTop: `1px solid rgba(77,127,255,0.2)`, background: 'rgba(2,2,9,0.95)', backdropFilter: 'blur(24px)' }}>
          <div style={{ display: 'flex', gap: 12 }}>
            <CyberInput value={input} onChange={e => setInput(e.target.value)} onKeyDown={e => e.key === 'Enter' && !e.shiftKey && send()} placeholder="// 输入指令，例如：我想生成 MNIST 上的 MLP 模型..." disabled={streaming} style={{ fontSize: 18, padding: '16px 22px' }} />
            <NeonBtn variant="solid" onClick={send} disabled={streaming || !input.trim()} style={{ padding: '16px 32px', fontSize: 17, letterSpacing: 3, whiteSpace: 'nowrap', minWidth: 120 }}>
              {streaming ? '···' : 'SEND'}
            </NeonBtn>
          </div>
        </div>
        <style>{`@keyframes blink{0%,100%{opacity:1}50%{opacity:0}} @keyframes orbit{to{transform:rotate(360deg)}}`}</style>
      </div>
    </div>
  );
}

// ─── MODEL ZOO ───

function ModelZooPage() {
  const [zoos, setZoos] = useState([]);
  const [showCreate, setShowCreate] = useState(false);
  const [newName, setNewName] = useState('');
  const [newArch, setNewArch] = useState('mlp_mnist');
  const [loading, setLoading] = useState(false);

  const ARCHS = [
    { value: 'mlp_mnist', label: 'MLP · MNIST', dataset: 'mnist' },
    { value: 'mlp_fashion_mnist', label: 'MLP · Fashion-MNIST', dataset: 'fashion_mnist' },
    { value: 'mlp_iris', label: 'MLP · Iris', dataset: 'iris' },
    { value: 'resnet20_cifar10', label: 'ResNet-20 · CIFAR-10', dataset: 'cifar10' },
  ];

  const load = useCallback(async () => {
    try { const d = await apiRequest('/model-zoo'); setZoos(d.model_zoos || []); } catch { }
  }, []);
  useEffect(() => { load(); }, [load]);

  async function create() {
    if (!newName.trim()) return;
    setLoading(true);
    try {
      const ds = ARCHS.find(a => a.value === newArch)?.dataset || 'unknown';
      await apiRequest(`/model-zoo?name=${encodeURIComponent(newName)}&architecture=${newArch}&dataset=${ds}`, { method: 'POST' });
      setShowCreate(false); setNewName(''); load();
    } catch (e) { alert(e.message); }
    finally { setLoading(false); }
  }

  async function del(id) {
    if (!window.confirm('确定删除？')) return;
    try { await apiRequest(`/model-zoo/${id}`, { method: 'DELETE' }); load(); } catch (e) { alert(e.message); }
  }

  return (
    <div style={{ padding: 36, minHeight: 'calc(100vh - 70px)', background: V.bgVoid, position: 'relative', overflow: 'hidden' }}>
      <HexGrid />
      <div style={{ position: 'relative', zIndex: 1 }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 28 }}>
          <SectionHead>⬡  MODEL ZOO 管理</SectionHead>
          <NeonBtn variant="solid" onClick={() => setShowCreate(true)} style={{ padding: '12px 28px', fontSize: 16, letterSpacing: 3 }}>
            + NEW ZOO
          </NeonBtn>
        </div>

        {zoos.length === 0 ? (
          <Panel style={{ padding: '60px 40px', textAlign: 'center' }}>
            <div style={{ fontSize: 56, opacity: 0.3, marginBottom: 16 }}>⬡</div>
            <div style={{ fontFamily: V.MONO, fontSize: 16, color: V.textDim, letterSpacing: 2 }}>
              // NO_MODEL_ZOO_FOUND · CREATE ONE OR USE AI AGENT
            </div>
          </Panel>
        ) : (
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fill, minmax(320px,1fr))', gap: 18 }}>
            {zoos.map(z => (
              <div key={z.id} className="u-up panel bracket" style={{ padding: 24 }}>
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', marginBottom: 16 }}>
                  <div style={{ fontFamily: V.HUD, fontSize: 18, fontWeight: 700, color: V.textWhite, letterSpacing: 2 }}>{z.name}</div>
                  <button onClick={() => del(z.id)} style={{
                    padding: '6px 14px', background: 'rgba(255,51,102,0.1)', color: V.red,
                    border: '1px solid rgba(255,51,102,0.3)', borderRadius: 6,
                    cursor: 'pointer', fontFamily: V.MONO, fontSize: 13, letterSpacing: 1
                  }}>DEL</button>
                </div>
                <div className="cyber-hr" />
                <div style={{ fontFamily: V.MONO, fontSize: 15, lineHeight: 2.2 }}>
                  <div><span style={{ color: V.textDim }}>ARCH····  </span><span style={{ color: V.cyan }}>{z.architecture}</span></div>
                  <div><span style={{ color: V.textDim }}>DATASET·  </span><span style={{ color: V.textBright }}>{z.dataset}</span></div>
                  <div><span style={{ color: V.textDim }}>MODELS··  </span>
                    <span style={{ color: V.green, fontWeight: 700, fontSize: 20, textShadow: `0 0 12px ${V.green}` }}>{z.num_models}</span>
                  </div>
                  <div style={{ color: V.textDim, fontSize: 12, marginTop: 4 }}>{z.id}</div>
                </div>
              </div>
            ))}
          </div>
        )}
      </div>

      {showCreate && (
        <div style={{
          position: 'fixed', inset: 0, background: 'rgba(0,0,0,0.75)',
          display: 'flex', justifyContent: 'center', alignItems: 'center',
          zIndex: 1000, backdropFilter: 'blur(8px)'
        }}>
          <div className="u-in panel bracket" style={{
            background: 'rgba(5,5,22,0.97)', border: `1.5px solid rgba(77,127,255,0.55)`,
            padding: 36, width: '90%', maxWidth: 480, borderRadius: 18,
            boxShadow: `0 0 80px rgba(77,127,255,0.25)`,
          }}>
            <div className="scan-line" />
            <div style={{ fontFamily: V.HUD, fontSize: 20, fontWeight: 700, color: V.textWhite, letterSpacing: 3, marginBottom: 6 }}>
              CREATE MODEL ZOO
            </div>
            <div style={{ fontFamily: V.MONO, fontSize: 13, color: V.textDim, marginBottom: 24, letterSpacing: 1 }}>
              // CONFIGURE NEW ZOO PARAMETERS
            </div>
            <div style={{ marginBottom: 18 }}>
              <CyberLabel>名称 / NAME</CyberLabel>
              <CyberInput value={newName} onChange={e => setNewName(e.target.value)} placeholder="e.g. MNIST MLP Zoo" />
            </div>
            <div style={{ marginBottom: 28 }}>
              <CyberLabel>架构 / ARCHITECTURE</CyberLabel>
              <CyberSelect value={newArch} onChange={e => setNewArch(e.target.value)}>
                {ARCHS.map(a => <option key={a.value} value={a.value}>{a.label}</option>)}
              </CyberSelect>
            </div>
            <div style={{ display: 'flex', gap: 12, justifyContent: 'flex-end' }}>
              <NeonBtn onClick={() => setShowCreate(false)} style={{ padding: '12px 24px', fontSize: 15, letterSpacing: 2 }}>
                CANCEL
              </NeonBtn>
              <NeonBtn variant="solid" onClick={create} disabled={loading} style={{ padding: '12px 28px', fontSize: 15, letterSpacing: 2 }}>
                {loading ? 'CREATING...' : 'CREATE'}
              </NeonBtn>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

// ─── TASK PROGRESS CARD ───

function parseTrainingMsg(msg) {
  // "Training: 2500/5000, loss=0.001234"
  const stepMatch = msg.match(/(\d+)\/(\d+)/);
  const lossMatch = msg.match(/loss[=:]?\s*([\d.eE+\-]+)/i);
  return {
    step: stepMatch ? parseInt(stepMatch[1]) : null,
    total: stepMatch ? parseInt(stepMatch[2]) : null,
    loss: lossMatch ? parseFloat(lossMatch[1]) : null,
  };
}

function parseGenerationMsg(msg) {
  // "Saved 7/10 models" or "Generating 10 models..."
  const match = msg.match(/(\d+)\/(\d+)/);
  return { saved: match ? parseInt(match[1]) : null, total: match ? parseInt(match[2]) : null };
}

function ElapsedTimer({ startTime }) {
  const [elapsed, setElapsed] = useState(0);
  useEffect(() => {
    if (!startTime) return;
    const update = () => setElapsed(Math.floor((Date.now() - new Date(startTime).getTime()) / 1000));
    update();
    const iv = setInterval(update, 1000);
    return () => clearInterval(iv);
  }, [startTime]);
  const h = String(Math.floor(elapsed / 3600)).padStart(2, '0');
  const m = String(Math.floor((elapsed % 3600) / 60)).padStart(2, '0');
  const s = String(elapsed % 60).padStart(2, '0');
  return <span>{h}:{m}:{s}</span>;
}

function TaskProgressCard({ task, taskType, showDownload = false }) {
  const isRunning = task.status === 'running';
  const isComplete = task.status === 'completed';
  const isFailed = task.status === 'failed';
  const isPending = task.status === 'pending';

  const pct = Math.min(100, Math.max(0, task.progress || 0));
  const SEGS = 20;
  const filledSegs = Math.round((pct / 100) * SEGS);

  // Color by status
  const accentColor = isComplete ? V.green : isFailed ? V.red : isRunning ? V.cyan : V.textDim;
  const bgAccent = isComplete ? 'rgba(0,255,136,0.06)' : isFailed ? 'rgba(255,51,102,0.07)' : isRunning ? 'rgba(0,245,255,0.05)' : 'rgba(77,127,255,0.04)';
  const borderAccent = isComplete ? 'rgba(0,255,136,0.35)' : isFailed ? 'rgba(255,51,102,0.35)' : isRunning ? 'rgba(0,245,255,0.35)' : 'rgba(77,127,255,0.2)';

  // Parse message metrics — model_zoo uses same N/M pattern as generation
  const isModelZoo = taskType === 'model_zoo';
  const metrics = taskType === 'training' ? parseTrainingMsg(task.message || '') : parseGenerationMsg(task.message || '');

  // Data stream chars for running animation
  const [streamTick, setStreamTick] = useState(0);
  useEffect(() => {
    if (!isRunning) return;
    const iv = setInterval(() => setStreamTick(n => n + 1), 120);
    return () => clearInterval(iv);
  }, [isRunning]);
  const streamChars = '01ABCDEFabcdef0110';
  const streamStr = Array.from({ length: 8 }, (_, i) =>
    streamChars[(streamTick + i * 3) % streamChars.length]
  ).join(' ');

  return (
    <div style={{
      padding: '20px 22px',
      background: bgAccent,
      borderRadius: 14,
      border: `1px solid ${borderAccent}`,
      transition: 'border-color 0.3s',
      position: 'relative',
      overflow: 'hidden',
    }}>
      {/* Running pulse on left edge */}
      {isRunning && (
        <div style={{
          position: 'absolute', left: 0, top: 0, bottom: 0, width: 3,
          background: `linear-gradient(to bottom, transparent, ${V.cyan}, transparent)`,
          animation: 'slideY 1.8s ease-in-out infinite',
        }} />
      )}

      {/* Header row */}
      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 14 }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
          {isRunning && (
            <span style={{
              display: 'inline-block', width: 8, height: 8, borderRadius: '50%',
              background: V.cyan, boxShadow: `0 0 10px ${V.cyan}`, animation: 'blink 0.8s infinite',
            }} />
          )}
          <span style={{ fontFamily: V.MONO, fontSize: 14, color: accentColor, letterSpacing: 2, textShadow: isRunning ? `0 0 8px ${V.cyan}` : 'none' }}>
            {task.task_id}
          </span>
        </div>
        <div style={{ display: 'flex', alignItems: 'center', gap: 12 }}>
          {isRunning && (
            <span style={{ fontFamily: V.MONO, fontSize: 12, color: V.textDim, letterSpacing: 1 }}>
              ⏱ <ElapsedTimer startTime={task.created_at} />
            </span>
          )}
          {isComplete && task.completed_at && task.created_at && (
            <span style={{ fontFamily: V.MONO, fontSize: 12, color: V.textDim, letterSpacing: 1 }}>
              ⏱ {Math.floor((new Date(task.completed_at) - new Date(task.created_at)) / 1000)}s
            </span>
          )}
          <span style={{
            padding: '3px 10px', borderRadius: 20, fontSize: 12, letterSpacing: 1,
            fontFamily: V.MONO, fontWeight: 600,
            background: isComplete ? 'rgba(0,255,136,0.15)' : isFailed ? 'rgba(255,51,102,0.15)' : isRunning ? 'rgba(0,245,255,0.15)' : 'rgba(77,127,255,0.1)',
            color: accentColor,
            border: `1px solid ${borderAccent}`,
          }}>
            {isComplete ? '✓ DONE' : isFailed ? '✗ FAILED' : isRunning ? '▶ RUNNING' : '◌ PENDING'}
          </span>
        </div>
      </div>

      {/* Segmented progress bar */}
      {(isRunning || isComplete || isFailed) && (
        <div style={{ marginBottom: 14 }}>
          {/* pct label */}
          <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 6 }}>
            <span style={{ fontFamily: V.MONO, fontSize: 12, color: V.textDim, letterSpacing: 1 }}>
              {taskType === 'training' && metrics.step != null
                ? `STEP ${metrics.step.toLocaleString()} / ${metrics.total?.toLocaleString()}`
                : (taskType === 'generation' || isModelZoo) && metrics.saved != null
                  ? `${isModelZoo ? 'MODEL' : 'GENERATED'} ${metrics.saved} / ${metrics.total}`
                  : 'PROGRESS'}
            </span>
            <span style={{ fontFamily: V.MONO, fontSize: 13, color: accentColor, letterSpacing: 1, fontWeight: 700 }}>
              {pct.toFixed(1)}%
            </span>
          </div>

          {/* Segmented bar */}
          <div style={{ display: 'flex', gap: 3, height: 14, alignItems: 'stretch' }}>
            {Array.from({ length: SEGS }, (_, i) => {
              const filled = i < filledSegs;
              const isEdge = i === filledSegs - 1 && isRunning;
              return (
                <div key={i} style={{
                  flex: 1, height: '100%', borderRadius: 3,
                  background: filled
                    ? isComplete ? V.green : (isEdge ? V.cyan : `rgba(0,245,255,${0.4 + (i / SEGS) * 0.6})`)
                    : 'rgba(255,255,255,0.06)',
                  boxShadow: filled && isEdge ? `0 0 12px ${V.cyan}, 0 0 4px ${V.cyan}` :
                    filled && isComplete ? `0 0 6px ${V.green}55` : 'none',
                  transition: 'background 0.3s, box-shadow 0.3s',
                  animation: isEdge ? 'edgePulse 0.6s ease-in-out infinite alternate' : 'none',
                }} />
              );
            })}
          </div>

          {/* Gradient underline glow */}
          {isRunning && (
            <div style={{
              height: 2, marginTop: 4, borderRadius: 2,
              background: `linear-gradient(90deg, transparent, ${V.cyan}88 ${pct}%, transparent ${pct + 5}%)`,
              filter: 'blur(2px)',
            }} />
          )}
        </div>
      )}

      {/* Metrics row */}
      <div style={{ display: 'flex', gap: 20, flexWrap: 'wrap', marginBottom: 8 }}>
        {/* Training: loss */}
        {taskType === 'training' && metrics.loss != null && (
          <div style={{ display: 'flex', flexDirection: 'column', gap: 2 }}>
            <span style={{ fontFamily: V.MONO, fontSize: 10, color: V.textDim, letterSpacing: 2 }}>LOSS</span>
            <span style={{
              fontFamily: V.MONO, fontSize: 18, fontWeight: 700,
              color: isRunning ? V.amber : V.textBright,
              textShadow: isRunning ? `0 0 12px ${V.amber}` : 'none',
              letterSpacing: 1,
            }}>
              {metrics.loss < 0.001 ? metrics.loss.toExponential(3) : metrics.loss.toFixed(6)}
            </span>
          </div>
        )}

        {/* Generation / Model Zoo: models count */}
        {(taskType === 'generation' || isModelZoo) && metrics.saved != null && (
          <div style={{ display: 'flex', flexDirection: 'column', gap: 2 }}>
            <span style={{ fontFamily: V.MONO, fontSize: 10, color: V.textDim, letterSpacing: 2 }}>
              {isModelZoo ? 'MODELS BUILT' : 'MODELS SAVED'}
            </span>
            <span style={{ fontFamily: V.MONO, fontSize: 22, fontWeight: 700, color: V.green, textShadow: `0 0 12px ${V.green}` }}>
              {metrics.saved} <span style={{ fontSize: 14, color: V.textDim }}>/ {metrics.total}</span>
            </span>
          </div>
        )}

        {/* Data stream (running only) */}
        {isRunning && (
          <div style={{
            marginLeft: 'auto', display: 'flex', alignItems: 'center',
            fontFamily: V.MONO, fontSize: 12, color: V.textDim, letterSpacing: 4,
            opacity: 0.5,
          }}>
            {streamStr}
          </div>
        )}
      </div>

      {/* Message */}
      <div style={{
        fontFamily: V.MONO, fontSize: 13, color: V.textDim, letterSpacing: 0.5,
        borderTop: '1px solid rgba(255,255,255,0.04)', paddingTop: 10, marginTop: 4,
        whiteSpace: 'nowrap', overflow: 'hidden', textOverflow: 'ellipsis',
      }}>
        {task.message}
      </div>

      {/* Completed result info */}
      {isComplete && task.result?.checkpoint_id && (
        <div style={{
          marginTop: 12, padding: '10px 14px',
          background: 'rgba(0,255,136,0.06)', border: '1px solid rgba(0,255,136,0.2)',
          borderRadius: 10, display: 'flex', gap: 20, flexWrap: 'wrap',
        }}>
          <span style={{ fontFamily: V.MONO, fontSize: 13, color: V.green }}>
            CKPT · {task.result.checkpoint_id}
          </span>
          {task.result.best_loss && (
            <span style={{ fontFamily: V.MONO, fontSize: 13, color: V.textDim }}>
              BEST_LOSS · {task.result.best_loss.toFixed(6)}
            </span>
          )}
          {task.result.weight_dim && (
            <span style={{ fontFamily: V.MONO, fontSize: 13, color: V.textDim }}>
              DIM · {task.result.weight_dim.toLocaleString()}
            </span>
          )}
        </div>
      )}

      {/* Download button for generation */}
      {showDownload && isComplete && task.result?.generated_files && (
        <div style={{ marginTop: 12 }}>
          <a href={`${API_BASE_URL}/generated/${task.task_id}/download-all`}
            style={{
              display: 'inline-flex', alignItems: 'center', gap: 8,
              padding: '9px 22px',
              background: 'rgba(0,245,255,0.08)', color: V.cyan,
              border: `1px solid rgba(0,245,255,0.3)`, borderRadius: 8,
              textDecoration: 'none', fontFamily: V.MONO, fontSize: 14, letterSpacing: 1,
              boxShadow: `0 0 12px rgba(0,245,255,0.15)`,
              transition: 'all 0.2s ease',
            }}>
            ↓ DOWNLOAD ALL · {task.result.n_samples} MODELS
          </a>
        </div>
      )}

      <style>{`
        @keyframes slideY {
          0%   { top: -30%; bottom: 70% }
          50%  { top: 25%; bottom: 25% }
          100% { top: 70%; bottom: -30% }
        }
        @keyframes edgePulse {
          from { opacity: 0.7; }
          to   { opacity: 1; box-shadow: 0 0 18px ${V.cyan}; }
        }
      `}</style>
    </div>
  );
}

function TaskProgressList({ tasks, taskType, showDownload = false }) {
  if (!tasks.length) return (
    <div style={{ textAlign: 'center', padding: '50px 20px', fontFamily: V.MONO, fontSize: 15, color: V.textDim, letterSpacing: 2, opacity: 0.5 }}>
      // NO_TASKS_FOUND
    </div>
  );
  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
      {tasks.map(t => (
        <TaskProgressCard key={t.task_id} task={t} taskType={taskType} showDownload={showDownload} />
      ))}
    </div>
  );
}


// ─── TRAINING PAGE ───

function TrainingPage({ onTaskStart, onTaskEnd }) {
  const [zoos, setZoos] = useState([]);
  const [tasks, setTasks] = useState([]);
  const [cfg, setCfg] = useState({ model_zoo_id: '', n_iters: 30000, hidden_dim: 512, batch_size: 8, learning_rate: 5e-4 });
  const [starting, setStarting] = useState(false);

  useEffect(() => { apiRequest('/model-zoo').then(d => setZoos(d.model_zoos || [])).catch(() => { }); }, []);
  useEffect(() => {
    const fn = () => apiRequest('/tasks?limit=20').then(d => {
      const ts = (d.tasks || []).filter(t => t.task_type === 'training');
      setTasks(ts);
      const running = ts.filter(t => t.status === 'running');
      if (running.length > 0) onTaskStart && onTaskStart(running.map(t => ({ type: 'training', taskId: t.task_id })));
      else onTaskEnd && onTaskEnd('training');
    }).catch(() => { });
    fn(); const iv = setInterval(fn, 3000); return () => clearInterval(iv);
  }, [onTaskStart, onTaskEnd]);

  async function start() {
    if (!cfg.model_zoo_id) { alert('请选择 Model Zoo'); return; }
    setStarting(true);
    try { await apiRequest('/train', { method: 'POST', body: JSON.stringify(cfg) }); }
    catch (e) { alert(e.message); }
    finally { setStarting(false); }
  }

  const fields = [
    ['n_iters', '迭代次数', 'number', 1],
    ['hidden_dim', '隐藏维度', 'number', 1],
    ['learning_rate', '学习率', 'number', 0.00001],
    ['batch_size', 'Batch Size', 'number', 1],
  ];

  const runningTask = tasks.find(t => t.status === 'running');

  return (
    <div style={{ padding: 36, minHeight: 'calc(100vh - 70px)', background: V.bgVoid, position: 'relative', overflow: 'hidden' }}>
      <HexGrid />
      <div style={{ position: 'relative', zIndex: 1 }}>
        <SectionHead>⟳  FLOW MATCHING TRAINING</SectionHead>
        <div style={{ display: 'grid', gridTemplateColumns: '400px 1fr', gap: 22 }}>

          {/* Config panel */}
          <Panel style={{ padding: 28 }}>
            <div style={{ fontFamily: V.MONO, fontSize: 14, color: V.cyan, letterSpacing: 2, marginBottom: 20, textShadow: `0 0 8px ${V.cyan}` }}>
              // TRAINING_CONFIGURATION
            </div>
            <div style={{ display: 'flex', flexDirection: 'column', gap: 18 }}>
              <div>
                <CyberLabel>Model Zoo</CyberLabel>
                <CyberSelect value={cfg.model_zoo_id} onChange={e => setCfg({ ...cfg, model_zoo_id: e.target.value })}>
                  <option value="">— SELECT ZOO —</option>
                  {zoos.map(z => <option key={z.id} value={z.id}>{z.name} ({z.num_models} models)</option>)}
                </CyberSelect>
              </div>
              <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 14 }}>
                {fields.map(([key, lbl, type, step]) => (
                  <div key={key}>
                    <CyberLabel>{lbl}</CyberLabel>
                    <CyberInput type={type} value={cfg[key]} style={{ fontSize: 17 }}
                      onChange={e => setCfg({ ...cfg, [key]: step < 1 ? parseFloat(e.target.value) : parseInt(e.target.value) })} />
                  </div>
                ))}
              </div>
              <NeonBtn variant="solid" onClick={start} disabled={starting || !!runningTask}
                style={{ width: '100%', padding: '16px', fontSize: 17, letterSpacing: 3, marginTop: 6 }}>
                {starting ? 'LAUNCHING...' : runningTask ? '⟳ TRAINING IN PROGRESS' : '▶  START TRAINING'}
              </NeonBtn>
            </div>
          </Panel>

          {/* Tasks panel */}
          <Panel style={{ padding: 28 }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 20 }}>
              <div style={{ fontFamily: V.MONO, fontSize: 14, color: V.cyan, letterSpacing: 2 }}>
                // TRAINING_TASKS
              </div>
              {tasks.length > 0 && (
                <span style={{ fontFamily: V.MONO, fontSize: 12, color: V.textDim, letterSpacing: 1 }}>
                  {tasks.filter(t => t.status === 'completed').length} completed · {tasks.filter(t => t.status === 'running').length} running
                </span>
              )}
            </div>
            <TaskProgressList tasks={tasks} taskType="training" />
          </Panel>
        </div>
      </div>
    </div>
  );
}

// ─── GENERATION PAGE ───

function GenerationPage({ onTaskStart, onTaskEnd }) {
  const [checkpoints, setCheckpoints] = useState([]);
  const [tasks, setTasks] = useState([]);
  const [cfg, setCfg] = useState({ checkpoint_id: '', n_samples: 10, n_steps: 50 });
  const [starting, setStarting] = useState(false);

  useEffect(() => { apiRequest('/checkpoints').then(d => setCheckpoints(d.checkpoints || [])).catch(() => { }); }, []);
  useEffect(() => {
    const fn = () => apiRequest('/tasks?limit=20').then(d => {
      const ts = (d.tasks || []).filter(t => t.task_type === 'generation');
      setTasks(ts);
      const running = ts.filter(t => t.status === 'running');
      if (running.length > 0) onTaskStart && onTaskStart(running.map(t => ({ type: 'generation', taskId: t.task_id })));
      else onTaskEnd && onTaskEnd('generation');
    }).catch(() => { });
    fn(); const iv = setInterval(fn, 3000); return () => clearInterval(iv);
  }, [onTaskStart, onTaskEnd]);

  async function start() {
    if (!cfg.checkpoint_id) { alert('请选择检查点'); return; }
    setStarting(true);
    try { await apiRequest('/generate', { method: 'POST', body: JSON.stringify(cfg) }); }
    catch (e) { alert(e.message); }
    finally { setStarting(false); }
  }

  const runningTask = tasks.find(t => t.status === 'running');

  return (
    <div style={{ padding: 36, minHeight: 'calc(100vh - 70px)', background: V.bgVoid, position: 'relative', overflow: 'hidden' }}>
      <HexGrid />
      <div style={{ position: 'relative', zIndex: 1 }}>
        <SectionHead>✦  WEIGHT GENERATION</SectionHead>
        <div style={{ display: 'grid', gridTemplateColumns: '400px 1fr', gap: 22 }}>

          {/* Config panel */}
          <Panel style={{ padding: 28 }}>
            <div style={{ fontFamily: V.MONO, fontSize: 14, color: V.cyan, letterSpacing: 2, marginBottom: 20 }}>
              // GENERATION_CONFIG
            </div>
            <div style={{ display: 'flex', flexDirection: 'column', gap: 18 }}>
              <div>
                <CyberLabel>检查点 / CHECKPOINT</CyberLabel>
                <CyberSelect value={cfg.checkpoint_id} onChange={e => setCfg({ ...cfg, checkpoint_id: e.target.value })}>
                  <option value="">— SELECT CHECKPOINT —</option>
                  {checkpoints.map(c => <option key={c.id} value={c.id}>{c.id}</option>)}
                </CyberSelect>
              </div>
              <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 14 }}>
                <div>
                  <CyberLabel>样本数 / SAMPLES</CyberLabel>
                  <CyberInput type="number" value={cfg.n_samples} style={{ fontSize: 17 }}
                    onChange={e => setCfg({ ...cfg, n_samples: parseInt(e.target.value) })} />
                </div>
                <div>
                  <CyberLabel>ODE 步数 / STEPS</CyberLabel>
                  <CyberInput type="number" value={cfg.n_steps} style={{ fontSize: 17 }}
                    onChange={e => setCfg({ ...cfg, n_steps: parseInt(e.target.value) })} />
                </div>
              </div>
              <NeonBtn variant="solid" onClick={start} disabled={starting || !!runningTask}
                style={{ width: '100%', padding: '16px', fontSize: 17, letterSpacing: 3, marginTop: 6 }}>
                {starting ? 'GENERATING...' : runningTask ? '✦ GENERATION IN PROGRESS' : '✦  GENERATE WEIGHTS'}
              </NeonBtn>
            </div>
          </Panel>

          {/* Tasks panel */}
          <Panel style={{ padding: 28 }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 20 }}>
              <div style={{ fontFamily: V.MONO, fontSize: 14, color: V.cyan, letterSpacing: 2 }}>
                // GENERATION_TASKS
              </div>
              {tasks.length > 0 && (
                <span style={{ fontFamily: V.MONO, fontSize: 12, color: V.textDim, letterSpacing: 1 }}>
                  {tasks.filter(t => t.status === 'completed').length} completed · {tasks.filter(t => t.status === 'running').length} running
                </span>
              )}
            </div>
            <TaskProgressList tasks={tasks} taskType="generation" showDownload />
          </Panel>
        </div>
      </div>
    </div>
  );
}

// ─── EVALUATION PAGE ───

function EvaluationPage() {
  const [genTasks, setGenTasks] = useState([]);
  const [evalTasks, setEvalTasks] = useState([]);
  const [evaluating, setEvaluating] = useState(false);

  useEffect(() => {
    const fn = () => apiRequest('/tasks?limit=50').then(d => {
      const all = d.tasks || [];
      setGenTasks(all.filter(t => t.task_type === 'generation' && t.status === 'completed'));
      setEvalTasks(all.filter(t => t.task_type === 'evaluation'));
    }).catch(() => { });
    fn(); const iv = setInterval(fn, 3000); return () => clearInterval(iv);
  }, []);

  async function evaluate(id) {
    setEvaluating(true);
    try { await apiRequest(`/evaluate?task_id=${id}`, { method: 'POST' }); }
    catch (e) { alert(e.message); }
    finally { setEvaluating(false); }
  }

  return (
    <div style={{ padding: 36, minHeight: 'calc(100vh - 70px)', background: V.bgVoid, position: 'relative', overflow: 'hidden' }}>
      <HexGrid />
      <div style={{ position: 'relative', zIndex: 1 }}>
        <SectionHead>◉  MODEL EVALUATION</SectionHead>
        <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 22 }}>
          {/* Ready to evaluate */}
          <Panel style={{ padding: 28 }}>
            <div style={{ fontFamily: V.MONO, fontSize: 14, color: V.cyan, letterSpacing: 2, marginBottom: 20 }}>// READY_TO_EVALUATE</div>
            {genTasks.length === 0 ? (
              <div style={{ textAlign: 'center', padding: '40px 0', fontFamily: V.MONO, fontSize: 15, color: V.textDim, letterSpacing: 1 }}>
                // NO_COMPLETED_GENERATION_TASKS
              </div>
            ) : genTasks.map(t => (
              <div key={t.task_id} style={{
                padding: '16px 18px', marginBottom: 12,
                background: 'rgba(10,10,35,0.7)', borderRadius: 12, border: `1px solid rgba(77,127,255,0.2)`,
              }}>
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                  <div>
                    <div style={{ fontFamily: V.MONO, fontSize: 15, color: V.cyan, letterSpacing: 1 }}>{t.task_id}</div>
                    <div style={{ fontFamily: V.MONO, fontSize: 13, color: V.textDim, marginTop: 4 }}>
                      {t.result?.architecture} · {t.result?.n_samples} models
                    </div>
                  </div>
                  <NeonBtn variant="solid" onClick={() => evaluate(t.task_id)} disabled={evaluating}
                    style={{ padding: '10px 20px', fontSize: 14, letterSpacing: 2 }}>
                    {evaluating ? '...' : 'EVALUATE'}
                  </NeonBtn>
                </div>
              </div>
            ))}
          </Panel>

          {/* Results */}
          <Panel style={{ padding: 28 }}>
            <div style={{ fontFamily: V.MONO, fontSize: 14, color: V.cyan, letterSpacing: 2, marginBottom: 20 }}>// EVALUATION_RESULTS</div>
            {evalTasks.length === 0 ? (
              <div style={{ textAlign: 'center', padding: '40px 0', fontFamily: V.MONO, fontSize: 15, color: V.textDim, letterSpacing: 1 }}>
                // NO_RESULTS_YET
              </div>
            ) : evalTasks.map(t => (
              <div key={t.task_id} style={{
                padding: '16px 18px', marginBottom: 12,
                background: 'rgba(10,10,35,0.7)', borderRadius: 12, border: `1px solid rgba(77,127,255,0.2)`,
              }}>
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 10 }}>
                  <span style={{ fontFamily: V.MONO, fontSize: 15, color: V.cyan }}>{t.task_id}</span>
                  <span className={STATUS_CLASS[t.status]}>{STATUS_LABEL[t.status]}</span>
                </div>
                {t.status === 'running' && <div style={{ marginBottom: 10 }}><ProgressBar value={t.progress || 0} /></div>}
                <div style={{ fontFamily: V.BODY, fontSize: 16, color: V.textMid, fontWeight: 500 }}>{t.message}</div>
                {t.result && (
                  <div style={{
                    marginTop: 14, padding: 18, background: 'rgba(0,255,136,0.06)',
                    borderRadius: 12, border: `1px solid rgba(0,255,136,0.25)`
                  }}>
                    <div style={{
                      fontFamily: V.HUD, fontSize: 32, fontWeight: 800, color: V.green,
                      textShadow: `0 0 20px ${V.green}, 0 0 50px rgba(0,255,136,0.5)`,
                      letterSpacing: 2, marginBottom: 4
                    }}>
                      {t.result.mean_accuracy}%
                      <span style={{ fontSize: 20, opacity: 0.6 }}> ± {t.result.std_accuracy}%</span>
                    </div>
                    <div style={{ fontFamily: V.MONO, fontSize: 13, color: `${V.green}80`, letterSpacing: 2, marginBottom: 12 }}>
                      MEAN_ACCURACY_SCORE
                    </div>
                    <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6 }}>
                      {(t.result.accuracies || []).map((a, i) => (
                        <span key={i} style={{
                          padding: '4px 12px',
                          background: 'rgba(0,255,136,0.1)', color: V.green,
                          border: `1px solid rgba(0,255,136,0.3)`,
                          borderRadius: 6, fontFamily: V.MONO, fontSize: 14,
                          boxShadow: `0 0 8px rgba(0,255,136,0.2)`,
                        }}>{a}%</span>
                      ))}
                    </div>
                  </div>
                )}
              </div>
            ))}
          </Panel>
        </div>
      </div>
    </div>
  );
}

// ─── FLOW MODELS (CHECKPOINTS) ───

function ModelsPage({ onNavigate }) {
  const [ckpts, setCkpts] = useState([]);
  const [loading, setLoading] = useState(false);
  const [renamingId, setRenamingId] = useState(null);
  const [renameVal, setRenameVal] = useState('');

  const load = useCallback(async () => {
    setLoading(true);
    try { const d = await apiRequest('/checkpoints'); setCkpts(d.checkpoints || []); } catch { }
    finally { setLoading(false); }
  }, []);
  useEffect(() => { load(); }, [load]);

  async function doDelete(id) {
    if (!window.confirm(`确定删除检查点 ${id}？此操作不可撤销。`)) return;
    try { await apiRequest(`/checkpoints/${id}`, { method: 'DELETE' }); load(); }
    catch (e) { alert(e.message); }
  }

  async function doRename(id) {
    if (!renameVal.trim()) { setRenamingId(null); return; }
    try {
      await fetch(`${API_BASE_URL}/checkpoints/${id}`, {
        method: 'PATCH', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ display_name: renameVal.trim() }),
      });
      setRenamingId(null); load();
    } catch (e) { alert(e.message); }
  }

  function doDownload(id) {
    const a = document.createElement('a');
    a.href = `${API_BASE_URL}/checkpoints/${id}/download`;
    a.download = `${id}.pt`;
    a.click();
  }

  const CFG_ITEMS = [
    ['架构', c => c.architecture || '—'],
    ['输入维度', c => c.actual_dim ? `${c.actual_dim}d (PCA)` : (c.flat_dim ? `${c.flat_dim}d` : '—')],
    ['隐藏维度', c => c.hidden_dim || '—'],
    ['训练步数', c => c.n_iters?.toLocaleString() || '—'],
  ];

  return (
    <div style={{ padding: 36, minHeight: 'calc(100vh - 70px)', background: V.bgVoid, position: 'relative', overflow: 'hidden' }}>
      <HexGrid />
      <div style={{ position: 'relative', zIndex: 1 }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 28 }}>
          <SectionHead>◈  FLOW MODELS</SectionHead>
          <NeonBtn onClick={load} style={{ padding: '10px 22px', fontFamily: V.MONO, fontSize: 13, letterSpacing: 2 }}>⟳ REFRESH</NeonBtn>
        </div>

        {loading && <div style={{ textAlign: 'center', padding: 60, fontFamily: V.MONO, color: V.textDim }}>LOADING...</div>}

        {!loading && ckpts.length === 0 && (
          <Panel style={{ padding: 48, textAlign: 'center' }}>
            <div style={{ fontSize: 52, marginBottom: 18, opacity: 0.3 }}>◈</div>
            <div style={{ fontFamily: V.MONO, fontSize: 16, color: V.textDim, letterSpacing: 2 }}>NO FLOW MODELS FOUND</div>
            <div style={{ fontFamily: V.BODY, fontSize: 15, color: V.textDim, marginTop: 10 }}>先完成训练，检查点将自动出现此处。</div>
          </Panel>
        )}

        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fill, minmax(420px, 1fr))', gap: 20 }}>
          {ckpts.map(ck => {
            const c = ck.config || ck;
            const name = ck.display_name || ck.id;
            const loss = typeof ck.best_loss === 'number' ? ck.best_loss.toFixed(6) : (ck.metrics?.best_loss?.toFixed(6) || '—');
            const isRenaming = renamingId === ck.id;

            return (
              <Panel key={ck.id} style={{ padding: 24, position: 'relative' }}>
                {/* Color accent */}
                <div style={{ position: 'absolute', top: 0, right: 0, width: 80, height: 80, borderRadius: '0 16px 0 80px', background: 'linear-gradient(135deg, rgba(77,127,255,0.12), rgba(176,96,255,0.08))', pointerEvents: 'none' }} />

                {/* Header */}
                <div style={{ display: 'flex', alignItems: 'flex-start', gap: 12, marginBottom: 18 }}>
                  <div style={{ width: 42, height: 42, borderRadius: 10, flexShrink: 0, background: 'linear-gradient(135deg, rgba(77,127,255,0.2), rgba(176,96,255,0.2))', border: '1px solid rgba(77,127,255,0.3)', display: 'flex', alignItems: 'center', justifyContent: 'center', fontSize: 20 }}>◈</div>
                  <div style={{ flex: 1, minWidth: 0 }}>
                    {isRenaming ? (
                      <div style={{ display: 'flex', gap: 8 }}>
                        <input value={renameVal} onChange={e => setRenameVal(e.target.value)}
                          onKeyDown={e => { if (e.key === 'Enter') doRename(ck.id); if (e.key === 'Escape') setRenamingId(null); }}
                          autoFocus
                          style={{ flex: 1, background: 'rgba(0,245,255,0.08)', border: '1px solid rgba(0,245,255,0.4)', borderRadius: 6, color: V.cyan, fontFamily: V.MONO, fontSize: 13, padding: '4px 8px' }} />
                        <button onClick={() => doRename(ck.id)} style={{ background: 'rgba(0,255,136,0.1)', border: '1px solid rgba(0,255,136,0.3)', borderRadius: 6, color: V.green, cursor: 'pointer', padding: '4px 10px', fontFamily: V.MONO, fontSize: 12 }}>✓</button>
                        <button onClick={() => setRenamingId(null)} style={{ background: 'transparent', border: '1px solid rgba(255,255,255,0.1)', borderRadius: 6, color: V.textDim, cursor: 'pointer', padding: '4px 10px', fontFamily: V.MONO, fontSize: 12 }}>✕</button>
                      </div>
                    ) : (
                      <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                        <div style={{ fontFamily: V.HUD, fontSize: 16, color: V.textWhite, fontWeight: 700, letterSpacing: 1, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>{name}</div>
                        <button onClick={() => { setRenamingId(ck.id); setRenameVal(name); }} title="重命名" style={{ background: 'transparent', border: 'none', cursor: 'pointer', color: V.textDim, fontSize: 14, padding: '2px' }}>
                          ✎
                        </button>
                      </div>
                    )}
                    <div style={{ fontFamily: V.MONO, fontSize: 11, color: V.textDim, marginTop: 3 }}>{ck.id}</div>
                  </div>
                </div>

                {/* Best loss badge */}
                <div style={{ display: 'flex', alignItems: 'center', gap: 10, marginBottom: 16, padding: '10px 14px', background: 'rgba(0,255,136,0.05)', border: '1px solid rgba(0,255,136,0.15)', borderRadius: 8 }}>
                  <span style={{ fontFamily: V.MONO, fontSize: 11, color: `${V.green}99`, letterSpacing: 1 }}>BEST LOSS</span>
                  <span style={{ fontFamily: V.HUD, fontSize: 20, color: V.green, textShadow: `0 0 12px ${V.green}`, letterSpacing: 2 }}>{loss}</span>
                </div>

                {/* Config grid */}
                <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '6px 12px', marginBottom: 18 }}>
                  {CFG_ITEMS.map(([label, fn]) => (
                    <div key={label} style={{ display: 'flex', flexDirection: 'column', gap: 2 }}>
                      <span style={{ fontFamily: V.MONO, fontSize: 10, color: V.textDim, letterSpacing: 1 }}>{label}</span>
                      <span style={{ fontFamily: V.BODY, fontSize: 14, color: V.textBright, fontWeight: 600 }}>{fn(c)}</span>
                    </div>
                  ))}
                </div>

                {/* Actions */}
                <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
                  <button onClick={() => onNavigate && onNavigate('generation')} style={{ flex: 1, padding: '9px 12px', background: 'rgba(0,245,255,0.08)', border: '1px solid rgba(0,245,255,0.3)', borderRadius: 8, color: V.cyan, cursor: 'pointer', fontFamily: V.MONO, fontSize: 12, letterSpacing: 1, transition: 'all 0.2s' }}
                    onMouseEnter={e => e.currentTarget.style.background = 'rgba(0,245,255,0.15)'}
                    onMouseLeave={e => e.currentTarget.style.background = 'rgba(0,245,255,0.08)'}>
                    ▶ 用于生成
                  </button>
                  <button onClick={() => doDownload(ck.id)} style={{ padding: '9px 14px', background: 'rgba(77,127,255,0.08)', border: '1px solid rgba(77,127,255,0.3)', borderRadius: 8, color: V.blue, cursor: 'pointer', fontFamily: V.MONO, fontSize: 12, letterSpacing: 1, transition: 'all 0.2s' }}
                    onMouseEnter={e => e.currentTarget.style.background = 'rgba(77,127,255,0.16)'}
                    onMouseLeave={e => e.currentTarget.style.background = 'rgba(77,127,255,0.08)'}>
                    ↓ 下载
                  </button>
                  <button onClick={() => doDelete(ck.id)} style={{ padding: '9px 14px', background: 'rgba(255,51,102,0.06)', border: '1px solid rgba(255,51,102,0.25)', borderRadius: 8, color: V.red, cursor: 'pointer', fontFamily: V.MONO, fontSize: 12, letterSpacing: 1, transition: 'all 0.2s' }}
                    onMouseEnter={e => e.currentTarget.style.background = 'rgba(255,51,102,0.16)'}
                    onMouseLeave={e => e.currentTarget.style.background = 'rgba(255,51,102,0.06)'}>
                    ✕ 删除
                  </button>
                </div>
              </Panel>
            );
          })}
        </div>
      </div>
    </div>
  );
}
// ─── APP ───

const LS_USER_KEY = 'cfmwg_user';
const LS_PAGE_KEY = 'cfmwg_page';

export default function App() {
  // Restore session from localStorage on first render
  const [user, setUser] = useState(() => {
    try { return JSON.parse(localStorage.getItem(LS_USER_KEY)) || null; } catch { return null; }
  });
  const [page, setPage] = useState(() => localStorage.getItem(LS_PAGE_KEY) || 'dashboard');
  // Running background tasks (shown in Navbar banner)
  const [runningTasks, setRunningTasks] = useState([]);

  const handleLogin = (u) => {
    localStorage.setItem(LS_USER_KEY, JSON.stringify(u));
    setUser(u);
  };

  const handleLogout = () => {
    localStorage.removeItem(LS_USER_KEY);
    localStorage.removeItem(LS_PAGE_KEY);
    setUser(null);
    setPage('dashboard');
  };

  const handleNavigate = (p) => {
    localStorage.setItem(LS_PAGE_KEY, p);
    setPage(p);
  };

  // Callbacks for TrainingPage / GenerationPage to report running tasks
  const handleTaskStart = useCallback((newTasks) => {
    setRunningTasks(prev => {
      const types = new Set(newTasks.map(t => t.type));
      const kept = prev.filter(t => !types.has(t.type));
      return [...kept, ...newTasks];
    });
  }, []);

  const handleTaskEnd = useCallback((type) => {
    setRunningTasks(prev => prev.filter(t => t.type !== type));
  }, []);

  if (!user) return <AuthPage onLogin={handleLogin} />;

  const pages = {
    dashboard: <DashboardPage />,
    assistant: <AssistantPage />,
    modelzoo: <ModelZooPage />,
    training: <TrainingPage onTaskStart={handleTaskStart} onTaskEnd={handleTaskEnd} />,
    models: <ModelsPage onNavigate={handleNavigate} />,
    generation: <GenerationPage onTaskStart={handleTaskStart} onTaskEnd={handleTaskEnd} />,
    evaluation: <EvaluationPage />,
  };

  return (
    <div style={{ minHeight: '100vh', background: V.bgVoid }}>
      <Navbar
        currentPage={page}
        onNavigate={handleNavigate}
        user={user}
        onLogout={handleLogout}
        runningTasks={runningTasks}
      />
      {pages[page] || <DashboardPage />}
    </div>
  );
}