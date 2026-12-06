import { detectPosts, findCentre, type Detector } from "./keypoints";
import { log } from "./log";
import type { Pt } from "./band";
import { netPlane, type Post, type Project } from "./measure";

// Below this heatmap peak a point is treated as not found. Real net photos score >= 0.74 so far, a screenshot
// without a net scored 0.0-0.59; provisional until more negatives are checked.
const MIN_SCORE = 0.3;
// The same for the net-centre model. On rendered evaluation scenes every right answer scored 0.89 or more and the
// one scene whose centre was hidden behind a person 0.51 (2026-12-06); this is halfway between. Provisional.
const MIN_CENTRE = 0.7;

export interface Timings {
  centre: number;
  posts: number;
}

export type Result =
  | {
      ok: true;
      center: number;
      toImg: Project;
      posts: [Post, Post];
      scores: number[];
      /** Where the band's top edge meets the centre strap; its height on the net plane is the result. */
      centerPt: Pt;
      /** The centre model's heatmap peak. */
      centreScore: number;
      timings: Timings;
    }
  | { ok: false; reason: string; timings: Partial<Timings> };

export async function analyze(image: ImageData, det: Detector, onStep: (label: string) => void = () => {}): Promise<Result> {
  onStep("ポストを探しています…");
  let t = performance.now();
  const { posts, coarse, scores } = await detectPosts(det, image);
  const timings: Partial<Timings> = { posts: performance.now() - t };
  log("ポスト（1段階目）", JSON.stringify(coarse), "scores", scores.map((s) => s.toFixed(2)).join(" "));
  log("ポスト（2段階目）", JSON.stringify(posts));
  const leftOk = Math.min(scores[0]!, scores[1]!) >= MIN_SCORE;
  const rightOk = Math.min(scores[2]!, scores[3]!) >= MIN_SCORE;
  if (!leftOk || !rightOk) {
    const which = !leftOk && !rightOk ? "両方" : !leftOk ? "左" : "右";
    return { ok: false, reason: `ポスト（${which}）が見つかりませんでした`, timings };
  }

  onStep("ネットの中央を探しています…");
  t = performance.now();
  const { toImg, toNet } = netPlane(posts[0], posts[1]);
  const c = await findCentre(det, image, toImg);
  timings.centre = performance.now() - t;
  log("ネット中央", `x=${Math.round(c.x)} y=${Math.round(c.y)} score ${c.score.toFixed(2)}`);
  if (c.score < MIN_CENTRE) return { ok: false, reason: "ネットの中央が見つかりませんでした", timings };
  return {
    ok: true,
    center: toNet(c.x, c.y)[1],
    toImg,
    posts,
    scores,
    centerPt: { x: c.x, y: c.y },
    centreScore: c.score,
    timings: timings as Timings,
  };
}
