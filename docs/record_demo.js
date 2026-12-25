// Record the dashboard tour of the README as a GIF and an MP4. See docs/DEVELOPMENT.md for the commands.
const { execFileSync } = require("child_process");
const fs = require("fs");
const os = require("os");
const path = require("path");
const { chromium } = require("playwright");

const [address = "http://127.0.0.1:8501", output = "demo"] = process.argv.slice(2);
const FRAME_MS = 100;
const SAMPLE = `machine_id,machine_type,air_temperature_k,process_temperature_k,rotational_speed_rpm,torque_nm,tool_wear_min
Press-01,L,298.1,308.6,1551,42.8,0
Press-02,M,303.4,311.7,1353,44.1,192
Mill-01,L,300.0,310.0,1400,58.0,220
Mill-02,H,298.5,309.0,2800,5.0,20
`;

// The recording has no system cursor, so the page draws one, together with a caption for each scene.
function addOverlay() {
  const pointer = document.createElement("div");
  pointer.innerHTML = '<svg width="26" height="26" viewBox="0 0 24 24"><path d="M4 2l15 11-7 1 4 7-3 1.5-4-7-5 5z" fill="#0B1F2E" stroke="#fff" stroke-width="1.5"/></svg>';
  pointer.style.cssText = "position:fixed;left:0;top:0;z-index:2147483647;pointer-events:none;transform:translate(640px,400px)";
  const caption = document.createElement("div");
  caption.id = "demo-caption";
  caption.style.cssText = "position:fixed;left:50%;bottom:18px;transform:translateX(-50%);z-index:2147483646;pointer-events:none;" +
    "background:#0B1F2E;color:#fff;font:600 19px 'Source Sans',sans-serif;padding:10px 20px;border-radius:8px;border:1px solid #3CC4B6;white-space:nowrap";
  document.body.append(caption, pointer);
  document.addEventListener("mousemove", (event) => { pointer.style.transform = `translate(${event.clientX - 4}px,${event.clientY - 2}px)`; }, true);
}

async function main() {
  const folder = fs.mkdtempSync(path.join(os.tmpdir(), "machineguard-demo-"));
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 1280, height: 800 }, deviceScaleFactor: 1.5 });
  const frames = [];
  let recording = false, finished = false, position = [640, 400];

  const capture = async () => {
    while (!finished) {
      const started = Date.now();
      if (recording) {
        const image = await page.screenshot({ type: "jpeg", quality: 95 });
        // A scene can end while its last frame is drawn. That frame may show the next page, so it is dropped.
        if (recording) {
          const name = `${String(frames.length).padStart(5, "0")}.jpg`;
          fs.writeFileSync(path.join(folder, name), image);
          frames.push({ name, started, scene });
        }
      }
      await page.waitForTimeout(Math.max(10, FRAME_MS - (Date.now() - started)));
    }
  };
  let scene = 0;
  const pause = (milliseconds) => page.waitForTimeout(milliseconds);
  const point = async (target) => {
    const box = await target.boundingBox();
    const end = [box.x + Math.min(box.width / 2, 120), box.y + box.height / 2];
    for (let step = 1; step <= 10; step++) {
      const part = step / 10;
      await page.mouse.move(position[0] + (end[0] - position[0]) * part, position[1] + (end[1] - position[1]) * part);
      await pause(35);
    }
    position = end;
  };
  const click = async (target) => { await point(target); await pause(150); await target.click(); };
  const enter = async (label, value) => {
    const field = page.getByLabel(label, { exact: true });
    await click(field);
    await field.fill(value);
    await field.press("Tab");
    await pause(500);
  };
  // Loading time is left out: recording stops after the click and continues when the page is complete.
  const open = async (link, ready, caption) => {
    if (link) {
      await click(page.getByRole("link", { name: link }).first());
      recording = false;
    }
    await ready.waitFor({ timeout: 120000 });
    await pause(2500);
    await page.evaluate((text) => { document.getElementById("demo-caption").textContent = text; }, caption);
    scene += 1;
    recording = true;
  };
  const scroll = async (distance) => {
    for (let step = 0; step < 12; step++) { await page.mouse.wheel(0, distance / 12); await pause(45); }
  };
  const button = (name) => page.getByRole("button", { name });

  await page.goto(address);
  await page.getByText("Guest mode").waitFor({ timeout: 300000 });
  await page.evaluate(addOverlay);
  await page.mouse.move(...position);
  const captured = capture();

  await open(null, page.getByText("Investigate first"), "See which predictions need attention first");
  await pause(2800);

  await open("Predictive Analysis", button("Run analysis"), "Enter six machine readings");
  await enter("Tool wear (min)", "220");
  await enter("Torque (Nm)", "58");
  await click(button("Run analysis"));
  await page.getByText("Failure score").first().waitFor();
  await page.evaluate(() => { document.getElementById("demo-caption").textContent = "Get a failure score and the reasons behind it"; });
  await pause(4200);

  await open("Batch Analysis", button("Analyze file"), "Rank a CSV file by failure risk");
  await page.locator("input[type=file]").setInputFiles({ name: "machines.csv", mimeType: "text/csv", buffer: Buffer.from(SAMPLE) });
  await page.getByText("rows are ready").waitFor();
  await pause(600);
  await click(button("Analyze file"));
  await page.getByText("Rows analyzed").waitFor();
  await pause(500);
  await page.mouse.move(800, 420);
  position = [800, 420];
  await scroll(330);
  await pause(2800);

  await open("Live Machines", page.getByText("Machines reporting"), "Follow simulated machines live");
  await pause(2200);
  await page.mouse.move(800, 420);
  position = [800, 420];
  await scroll(330);
  await pause(3000);

  await open("Model Monitoring", page.getByText("Model performance").first(), "Monitor model quality and input drift");
  await pause(3200);

  recording = false;
  finished = true;
  await captured;
  await browser.close();

  // Frames keep their real duration, except across the cuts between scenes.
  const list = frames.map((frame, index) => {
    const next = frames[index + 1];
    const seconds = next && next.scene === frame.scene ? (next.started - frame.started) / 1000 : FRAME_MS / 1000;
    return `file '${frame.name}'\nduration ${seconds.toFixed(3)}`;
  });
  fs.writeFileSync(path.join(folder, "frames.txt"), `${list.join("\n")}\nfile '${frames[frames.length - 1].name}'\n`);
  const encode = (...options) => execFileSync("ffmpeg", ["-y", "-loglevel", "error", "-f", "concat", "-i", path.join(folder, "frames.txt"), ...options]);
  encode("-vf", "fps=30,format=yuv420p", "-c:v", "libx264", "-crf", "18", "-preset", "slow", "-movflags", "+faststart", `${output}.mp4`);
  encode("-vf", "fps=8,scale=1100:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=160:stats_mode=full[p];[b][p]paletteuse=dither=none:diff_mode=rectangle", `${output}.gif`);
  fs.rmSync(folder, { recursive: true });
  for (const type of ["mp4", "gif"]) console.log(`${output}.${type}: ${(fs.statSync(`${output}.${type}`).size / 1e6).toFixed(1)} MB`);
  console.log(`${frames.length} frames`);
}

main().catch((error) => { console.error(error); process.exit(1); });
