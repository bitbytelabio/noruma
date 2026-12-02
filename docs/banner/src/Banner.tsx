import { AbsoluteFill, Easing, Interactive, interpolate, useCurrentFrame, useVideoConfig } from "remotion";

const MONO = "'SF Mono', Menlo, monospace";
const RED = "#ff2b4a";
const FG = "#e8ecf2";
const MUTED = "#7d8590";
const DIM = "#4a5160";
const GREEN = "#3ddc84";
const AMBER = "#ffb02e";

const clamp = { extrapolateLeft: "clamp", extrapolateRight: "clamp" } as const;
const ease = Easing.bezier(0.16, 1, 0.3, 1);

// Terminal script: one row per line, shown at `at` seconds. Generated, so not Studio-editable.
type Row = { at: number; parts: [string, string][] };
const ROWS: Row[] = [
  { at: 1.8, parts: [[RED, "● "], [FG, "Grep"], [MUTED, '("api_key|secret", **/*.env)']] },
  { at: 2.15, parts: [[DIM, "  ⎿ "], [MUTED, "12 hits in 5 files"]] },
  { at: 2.6, parts: [[AMBER, "? "], [FG, "allow Bash "], [MUTED, "nmap -sV 10.0.0.4"], [FG, " [y/N] "], [GREEN, "y"]] },
  { at: 3.05, parts: [[RED, "● "], [FG, "Bash"], [MUTED, "(nmap -sV 10.0.0.4)"]] },
  { at: 3.4, parts: [[DIM, "  ⎿ "], [MUTED, "22/ssh  80/http  5432/postgres"]] },
  { at: 3.85, parts: [[AMBER, "↻ "], [MUTED, "429 on account #1 · rotated → "], [FG, "#2"]] },
  { at: 4.3, parts: [[RED, "● "], [FG, "Write"], [MUTED, "(findings.md)"]] },
  { at: 4.75, parts: [[GREEN, "✓ "], [FG, "completed"], [MUTED, " · 9 turns · in 48k / out 3.1k"]] },
];
const COMMAND = 'noruma run "recon the staging box"';

export const Banner: React.FC = () => {
  return (
    <AbsoluteFill style={{ backgroundColor: "#06070a", fontFamily: MONO, overflow: "hidden" }}>
      <Backdrop />
      <FadeOut>
        <div style={{ position: "absolute", left: 56, top: 66, width: 570 }}>
          <Eyebrow />
          <Title />
          <Tagline />
          <Chips />
        </div>
        <Terminal />
      </FadeOut>
    </AbsoluteFill>
  );
};

/** Static grid, red glow and scanlines. */
const Backdrop: React.FC = () => (
  <AbsoluteFill>
    <svg width="100%" height="100%">
      <defs>
        <pattern id="grid" width="40" height="40" patternUnits="userSpaceOnUse">
          <path d="M 40 0 L 0 0 0 40" fill="none" stroke="#11141a" strokeWidth="1" />
        </pattern>
        <radialGradient id="glow" cx="18%" cy="30%" r="45%">
          <stop offset="0%" stopColor={RED} stopOpacity="0.16" />
          <stop offset="100%" stopColor={RED} stopOpacity="0" />
        </radialGradient>
      </defs>
      <rect width="100%" height="100%" fill="url(#grid)" />
      <rect width="100%" height="100%" fill="url(#glow)" />
    </svg>
    <AbsoluteFill
      style={{ backgroundImage: "repeating-linear-gradient(0deg, rgba(0,0,0,0.22) 0px, rgba(0,0,0,0.22) 1px, transparent 1px, transparent 3px)" }}
    />
  </AbsoluteFill>
);

const FadeOut: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const frame = useCurrentFrame();
  const { fps, durationInFrames } = useVideoConfig();
  return (
    <AbsoluteFill style={{ opacity: interpolate(frame, [durationInFrames - 0.5 * fps, durationInFrames], [1, 0], clamp) }}>
      {children}
    </AbsoluteFill>
  );
};

const Eyebrow: React.FC = () => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();
  return (
    <Interactive.Div
      name="Eyebrow"
      style={{
        color: RED,
        fontSize: 15,
        fontWeight: 700,
        letterSpacing: 4,
        opacity: interpolate(frame, [0, 0.4 * fps], [0, 1], clamp),
        translate: interpolate(frame, [0, 0.6 * fps], ["-16px 0px", "0px 0px"], { ...clamp, easing: ease }),
      }}
    >
      ▍REDTEAM PLATFORM · AGENT CORE
    </Interactive.Div>
  );
};

const Title: React.FC = () => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();
  // Short RGB-split glitch while the title lands, and again mid-loop.
  const glitch = (frame > 0.15 * fps && frame < 0.45 * fps) || (frame > 3.0 * fps && frame < 3.12 * fps);
  const shift = glitch ? (frame % 2 === 0 ? 5 : -4) : 0;
  const cursorOn = Math.floor(frame / (0.4 * fps)) % 2 === 0;
  return (
    <Interactive.Div
      name="Title"
      style={{
        color: "#ffffff",
        fontSize: 96,
        fontWeight: 800,
        letterSpacing: -4,
        lineHeight: 1,
        marginTop: 14,
        opacity: interpolate(frame, [0.1 * fps, 0.5 * fps], [0, 1], clamp),
        translate: interpolate(frame, [0.1 * fps, 0.9 * fps], ["0px 24px", "0px 0px"], { ...clamp, easing: ease }),
        textShadow: `${shift}px 0 ${RED}, ${-shift}px 0 #2de2e6`,
      }}
    >
      noruma
      <span style={{ color: RED, opacity: cursorOn ? 1 : 0 }}>_</span>
      <span style={{ color: MUTED, fontSize: 34, fontWeight: 400, letterSpacing: 2, marginLeft: 18, fontFamily: "'Hiragino Sans', 'Noto Sans JP', sans-serif", textShadow: "none" }}>
        ノルマ
      </span>
    </Interactive.Div>
  );
};

const Tagline: React.FC = () => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();
  return (
    <Interactive.Div
      name="Tagline"
      style={{
        color: FG,
        fontSize: 18,
        lineHeight: 1.5,
        marginTop: 18,
        opacity: interpolate(frame, [0.5 * fps, 1.1 * fps], [0, 1], clamp),
        translate: interpolate(frame, [0.5 * fps, 1.2 * fps], ["0px 12px", "0px 0px"], { ...clamp, easing: ease }),
      }}
    >
      Autonomous agents that read, write and execute —
      <br />
      <span style={{ color: MUTED }}>gated by permissions, held to a budget.</span>
    </Interactive.Div>
  );
};

const CHIPS = ["harness", "permissions", "OAuth pool", "MCP", "pure Rust"];

const Chips: React.FC = () => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();
  return (
    <div style={{ display: "flex", flexWrap: "wrap", gap: 8, marginTop: 24 }}>
      {CHIPS.map((chip, i) => {
        const start = (1.1 + i * 0.12) * fps;
        return (
          <div
            key={chip}
            style={{
              color: FG,
              fontSize: 13,
              padding: "5px 11px",
              border: `1px solid ${i === 0 ? RED : "#2a2f3a"}`,
              backgroundColor: i === 0 ? "rgba(255,43,74,0.12)" : "#0d1016",
              borderRadius: 6,
              opacity: interpolate(frame, [start, start + 0.3 * fps], [0, 1], clamp),
              translate: interpolate(frame, [start, start + 0.4 * fps], ["0px 10px", "0px 0px"], { ...clamp, easing: ease }),
            }}
          >
            <span style={{ color: RED }}>#</span> {chip}
          </div>
        );
      })}
    </div>
  );
};

const Terminal: React.FC = () => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();
  const typed = Math.round(interpolate(frame, [0.7 * fps, 1.6 * fps], [0, COMMAND.length], clamp));
  const turns = Math.round(interpolate(frame, [1.8 * fps, 4.75 * fps], [0, 9], clamp));
  const context = interpolate(frame, [1.8 * fps, 4.75 * fps], [0, 0.41], clamp);
  return (
    <Interactive.Div
      name="Terminal"
      style={{
        position: "absolute",
        left: 640,
        top: 46,
        width: 508,
        height: 308,
        backgroundColor: "#0b0d12",
        border: "1px solid #232834",
        borderRadius: 10,
        boxShadow: `0 0 0 1px rgba(255,43,74,0.08), 0 20px 60px rgba(0,0,0,0.6)`,
        overflow: "hidden",
        opacity: interpolate(frame, [0.3 * fps, 0.8 * fps], [0, 1], clamp),
        translate: interpolate(frame, [0.3 * fps, 1.0 * fps], ["30px 0px", "0px 0px"], { ...clamp, easing: ease }),
      }}
    >
      <div style={{ display: "flex", alignItems: "center", gap: 7, padding: "10px 14px", borderBottom: "1px solid #1a1e27", backgroundColor: "#0f1218" }}>
        <Dot color={RED} />
        <Dot color="#3a3f4b" />
        <Dot color="#3a3f4b" />
        <span style={{ color: DIM, fontSize: 12, marginLeft: 10 }}>noruma · session 7f3a · bypass: off</span>
      </div>
      <div style={{ padding: "12px 16px", fontSize: 14, lineHeight: 1.62 }}>
        <div style={{ color: FG }}>
          <span style={{ color: GREEN }}>❯ </span>
          {COMMAND.slice(0, typed)}
          {typed < COMMAND.length || frame < 1.8 * fps ? <span style={{ color: FG }}>█</span> : null}
        </div>
        {ROWS.map((row, i) => {
          const start = row.at * fps;
          return (
            <div
              key={i}
              style={{
                whiteSpace: "nowrap",
                opacity: interpolate(frame, [start, start + 0.12 * fps], [0, 1], clamp),
                translate: interpolate(frame, [start, start + 0.2 * fps], ["-6px 0px", "0px 0px"], clamp),
              }}
            >
              {row.parts.map(([color, text], j) => (
                <span key={j} style={{ color }}>
                  {text}
                </span>
              ))}
            </div>
          );
        })}
      </div>
      <div
        style={{
          position: "absolute",
          left: 0,
          right: 0,
          bottom: 0,
          display: "flex",
          gap: 22,
          padding: "8px 16px",
          fontSize: 12,
          color: DIM,
          borderTop: "1px solid #1a1e27",
          backgroundColor: "#0f1218",
        }}
      >
        <span>
          turns <span style={{ color: FG }}>{turns}</span>/30
        </span>
        <span style={{ display: "flex", alignItems: "center", gap: 8 }}>
          context
          <span style={{ width: 90, height: 5, backgroundColor: "#1d222c", borderRadius: 3, overflow: "hidden" }}>
            <span style={{ display: "block", height: "100%", width: `${context * 100}%`, backgroundColor: RED }} />
          </span>
          <span style={{ color: FG }}>{Math.round(context * 100)}%</span>
        </span>
        <span>
          pool <span style={{ color: GREEN }}>●●</span>
          <span style={{ color: DIM }}>○</span>
        </span>
      </div>
    </Interactive.Div>
  );
};

const Dot: React.FC<{ color: string }> = ({ color }) => (
  <span style={{ width: 10, height: 10, borderRadius: 5, backgroundColor: color, display: "inline-block" }} />
);
