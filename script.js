const pad = document.getElementById("pad");
const ctx = pad.getContext("2d", { willReadFrequently: true });
const guess = document.getElementById("guess");
let model, classes, drawing = false;

ctx.lineWidth = 12;
ctx.lineCap = ctx.lineJoin = "round";
ctx.strokeStyle = "#000";

async function loadModel() {
  const saved = await (await fetch("model.json")).json();
  classes = saved.classes;
  // Must match the layers in train.py
  model = tf.sequential({ layers: [
    tf.layers.conv2d({ inputShape: [28, 28, 1], filters: 16, kernelSize: 3, activation: "relu" }),
    tf.layers.maxPooling2d({ poolSize: 2 }),
    tf.layers.conv2d({ filters: 32, kernelSize: 3, activation: "relu" }),
    tf.layers.maxPooling2d({ poolSize: 2 }),
    tf.layers.flatten(),
    tf.layers.dense({ units: 64, activation: "relu" }),
    tf.layers.dense({ units: classes.length, activation: "softmax" }),
  ]});
  model.setWeights(saved.weights.map(w => tf.tensor(w.data, w.shape)));
  document.getElementById("hint").textContent = "Draw one of these: " + classes.join(", ");
  guess.textContent = "Start drawing";
}

function position(e) {
  const r = pad.getBoundingClientRect();
  return [(e.clientX - r.left) * pad.width / r.width,
          (e.clientY - r.top) * pad.height / r.height];
}

pad.addEventListener("pointerdown", e => {
  drawing = true;
  pad.setPointerCapture(e.pointerId);
  ctx.beginPath();
  ctx.moveTo(...position(e));
});

pad.addEventListener("pointermove", e => {
  if (!drawing) return;
  ctx.lineTo(...position(e));
  ctx.stroke();
});

pad.addEventListener("pointerup", () => { drawing = false; predict(); });

document.getElementById("clear").addEventListener("click", () => {
  ctx.clearRect(0, 0, pad.width, pad.height);
  if (model) guess.textContent = "Start drawing";
});

// Crop to the doodle, centre it, shrink to 28x28
function prepare() {
  const { data } = ctx.getImageData(0, 0, pad.width, pad.height);
  let left = pad.width, top = pad.height, right = 0, bottom = 0;
  for (let y = 0; y < pad.height; y++) {
    for (let x = 0; x < pad.width; x++) {
      if (data[(y * pad.width + x) * 4 + 3] > 0) {
        left = Math.min(left, x); right = Math.max(right, x);
        top = Math.min(top, y); bottom = Math.max(bottom, y);
      }
    }
  }
  if (right < left) return null;

  const w = right - left + 1, h = bottom - top + 1;
  const scale = 26 / Math.max(w, h);
  const small = document.createElement("canvas");
  small.width = small.height = 28;
  const s = small.getContext("2d");
  s.drawImage(pad, left, top, w, h,
              (28 - w * scale) / 2, (28 - h * scale) / 2, w * scale, h * scale);

  // Alpha channel: ink = 1, empty = 0, same as the training data
  const pixels = s.getImageData(0, 0, 28, 28).data;
  const input = [];
  for (let i = 3; i < pixels.length; i += 4) input.push(pixels[i] / 255);
  return input;
}

function predict() {
  const input = model && prepare();
  if (!input) return;
  const scores = tf.tidy(() => model.predict(tf.tensor4d(input, [1, 28, 28, 1])).dataSync());
  const best = scores.indexOf(Math.max(...scores));
  guess.textContent = `I think it's a ${classes[best]} (${Math.round(scores[best] * 100)}%)`;
}

loadModel().catch(err => {
  console.error(err);
  guess.textContent = "Couldn't load the model. Add model.json to this folder and use Live Server.";
});
