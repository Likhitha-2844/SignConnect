
import { FilesetResolver, HandLandmarker } from "@mediapipe/tasks-vision";

export const HAND_CONNECTIONS = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [17, 18], [18, 19], [19, 20],
  [0, 17],
];

const MEDIAPIPE_MODEL_URL =
  "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task";

export async function createHandLandmarker() {
  const vision = await FilesetResolver.forVisionTasks("/static/wasm");

  const options = {
    runningMode: "VIDEO",
    numHands: 2,
    minHandDetectionConfidence: 0.5,
    minHandPresenceConfidence: 0.5,
    minTrackingConfidence: 0.5,
  };

  try {
    return await HandLandmarker.createFromOptions(vision, {
      ...options,
      baseOptions: {
        modelAssetPath: MEDIAPIPE_MODEL_URL,
        delegate: "GPU",
      },
    });
  } catch (gpuError) {
    console.warn("MediaPipe GPU initialization failed. Trying CPU.", gpuError);

    return await HandLandmarker.createFromOptions(vision, {
      ...options,
      baseOptions: {
        modelAssetPath: MEDIAPIPE_MODEL_URL,
        delegate: "CPU",
      },
    });
  }
}

export function drawHandSkeleton(canvas, hands) {
  if (!canvas) return;

  const ctx = canvas.getContext("2d");
  const w = canvas.width;
  const h = canvas.height;

  ctx.clearRect(0, 0, w, h);

  hands.forEach((hand) => {
    const pts = hand.points;

    ctx.lineWidth = 3;
    ctx.strokeStyle = "#3b82f6";

    HAND_CONNECTIONS.forEach(([s, e]) => {
      if (s < pts.length && e < pts.length) {
        ctx.beginPath();
        ctx.moveTo((1 - pts[s].x) * w, pts[s].y * h);
        ctx.lineTo((1 - pts[e].x) * w, pts[e].y * h);
        ctx.stroke();
      }
    });

    pts.forEach((p) => {
      ctx.fillStyle = "#10b981";
      ctx.beginPath();
      ctx.arc((1 - p.x) * w, p.y * h, 5, 0, Math.PI * 2);
      ctx.fill();

      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 1.5;
      ctx.stroke();
    });
  });
}

export function extractMirroredHands(results) {
  const handsPayload = [];

  if (results?.landmarks?.length) {
    results.landmarks.forEach((lmList, idx) => {
      const side =
        results.handednesses?.[idx]?.[0]?.categoryName || "Right";

      const mirroredPoints = lmList.map((pt) => ({
        x: Number((1 - pt.x).toFixed(4)),
        y: Number(pt.y.toFixed(4)),
        z: Number(pt.z.toFixed(4)),
      }));

      handsPayload.push({
        side,
        points: lmList.map((pt) => ({
          x: Number(pt.x.toFixed(4)),
          y: Number(pt.y.toFixed(4)),
          z: Number(pt.z.toFixed(4)),
        })),
        mirroredPoints,
      });
    });
  }

  return handsPayload;
}
