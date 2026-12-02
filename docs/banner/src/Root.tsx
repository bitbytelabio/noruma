import { Composition } from "remotion";
import { Banner } from "./Banner";

export const Root: React.FC = () => (
  <Composition id="Banner" component={Banner} durationInFrames={150} fps={30} width={1200} height={400} />
);
