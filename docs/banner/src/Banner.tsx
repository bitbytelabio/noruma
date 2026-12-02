import { AbsoluteFill, interpolate, spring, useCurrentFrame, useVideoConfig } from "remotion";

const BG = "#0d1117";
const FG = "#e6edf3";
const MUTED = "#8b949e";
const ACCENT = "#f74c00";

const pills = ["Agent Harness SDK", "Multi-account OAuth", "Claude Code Max", "OpenAI Codex", "Turn & context budgets", "MCP"];
const routes = ["/v1/messages", "/v1/responses", "/v1/chat/completions"];

export const Banner: React.FC = () => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();
  const title = spring({ frame, fps, config: { damping: 200 } });
  const fadeOut = interpolate(frame, [135, 150], [1, 0], { extrapolateLeft: "clamp" });

  return (
    <AbsoluteFill style={{ backgroundColor: BG, fontFamily: "Menlo, monospace", padding: 56, opacity: fadeOut }}>
      <div style={{ color: ACCENT, fontSize: 88, fontWeight: 700, transform: `translateY(${(1 - title) * 30}px)`, opacity: title }}>
        noruma
        <span style={{ color: MUTED, fontSize: 40, fontWeight: 400, marginLeft: 24, fontFamily: "'Hiragino Sans', 'Noto Sans JP', sans-serif" }}>ノルマ</span>
      </div>
      <div style={{ color: FG, fontSize: 30, marginTop: 8, opacity: interpolate(frame, [10, 30], [0, 1], { extrapolateRight: "clamp" }) }}>
        A pure-Rust agent harness that works to a quota
      </div>
      <div style={{ display: "flex", flexWrap: "wrap", gap: 12, marginTop: 36 }}>
        {pills.map((p, i) => {
          const s = spring({ frame: frame - 30 - i * 6, fps, config: { damping: 200 } });
          return (
            <div key={p} style={{ color: FG, fontSize: 22, border: `2px solid ${ACCENT}`, borderRadius: 999, padding: "6px 18px", opacity: s, transform: `scale(${0.8 + s * 0.2})` }}>
              {p}
            </div>
          );
        })}
      </div>
      <div style={{ display: "flex", gap: 28, marginTop: 36, fontSize: 22 }}>
        {routes.map((r, i) => (
          <div key={r} style={{ color: MUTED, opacity: interpolate(frame, [80 + i * 10, 95 + i * 10], [0, 1], { extrapolateLeft: "clamp", extrapolateRight: "clamp" }) }}>
            <span style={{ color: ACCENT }}>POST</span> {r}
          </div>
        ))}
      </div>
    </AbsoluteFill>
  );
};
