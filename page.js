"use strict";
const el = id => document.getElementById(id);
const byId = new Map(CASES.map(scene => [scene.prompt_id, scene]));
const file = (id, ext) => "assets/" + id + "." + ext;
const selected = ["p0272", "p0518", "p1012", "p1002", "p1004", "p1001"];
function selectButtons(container, options, label, choose, first) {
  const buttons = options.map(value => {
    const button = document.createElement("button");
    button.type = "button";
    button.setAttribute("aria-pressed", String(value === first));
    button.setAttribute("aria-label", label(value));
    button.textContent = label(value);
    button.onclick = () => {
      buttons.forEach(b => b.setAttribute("aria-pressed", String(b === button)));
      choose(value);
    };
    container.append(button);
    return button;
  });
}
function setVideo(video, id, label, play) {
  video.pause();
  video.poster = file(id, "jpg");
  video.src = file(id, "mp4");
  video.setAttribute("aria-label", label);
  if (play) video.play().catch(() => {});
}
const nameOf = id => byId.get(id).scene;
function showComparison(id) {
  setVideo(el("compVideo"), "compare-" + id, nameOf(id) + ", six-method comparison", true);
  el("compPrompt").textContent = byId.get(id).prompt;
}
el("compPrompt").textContent = byId.get(selected[0]).prompt;
selectButtons(el("choices"), selected, nameOf, showComparison, selected[0]);
const modal = el("viewer");
function galleryAsset(scene) {
  return GALLERY_EXCERPTS[scene.prompt_id] ? "highlight-" + scene.prompt_id : scene.prompt_id;
}
function openScene(scene) {
  el("modalName").textContent = scene.scene;
  el("modalPrompt").textContent = scene.prompt;
  const canSwitch = Boolean(GALLERY_EXCERPTS[scene.prompt_id]);
  const sourceSwitch = el("modalSwitch");
  sourceSwitch.hidden = !canSwitch;
  function showSource(excerpt) {
    const kind = excerpt ? "Selected excerpt" : "Full video";
    el("modalKind").textContent = kind;
    sourceSwitch.textContent = excerpt ? "Play full video" : "Play selected excerpt";
    sourceSwitch.onclick = () => showSource(!excerpt);
    setVideo(el("modalVideo"), excerpt ? galleryAsset(scene) : scene.prompt_id, scene.scene + ", " + kind.toLowerCase(), true);
  }
  modal.showModal();
  showSource(canSwitch);
}
modal.addEventListener("close", () => {
  const video = el("modalVideo");
  video.pause(); video.removeAttribute("src"); video.load();
});
el("close").onclick = () => modal.close();
modal.addEventListener("click", event => {
  const rect = modal.getBoundingClientRect();
  if (event.target === modal && (event.clientX < rect.left || event.clientX > rect.right || event.clientY < rect.top || event.clientY > rect.bottom)) modal.close();
});
function renderPrompt(scene) {
  const card = document.createElement("button");
  card.type = "button";
  card.className = "card";
  card.setAttribute("aria-label", "Play video: " + scene.prompt);
  card.setAttribute("aria-haspopup", "dialog");

  const still = document.createElement("span");
  still.className = "still";
  const img = new Image();
  img.loading = "lazy";
  img.alt = "";
  img.src = file(galleryAsset(scene), "jpg");
  const back = new Image();
  back.className = "print-back";
  back.loading = "lazy";
  back.alt = "";
  back.src = file(scene.prompt_id, "jpg");
  img.className = "print-front";
  const play = document.createElement("i");
  play.textContent = "▶";
  play.setAttribute("aria-hidden", "true");
  still.append(back, img, play);

  const caption = document.createElement("span");
  caption.className = "card-prompt";
  caption.textContent = scene.prompt;
  card.append(still, caption);
  card.onclick = () => openScene(scene);
  return card;
}

const grid = el("cards");
const more = el("more");
const firstPageSize = 9;
function appendPrompts(start, end) {
  for (const id of GALLERY_IDS.slice(start, end)) grid.append(renderPrompt(byId.get(id)));
}
appendPrompts(0, firstPageSize);
more.hidden = GALLERY_IDS.length <= firstPageSize;
if (!more.hidden) more.textContent = "Show " + (GALLERY_IDS.length - firstPageSize) + " more prompts";
more.onclick = () => {
  appendPrompts(firstPageSize);
  more.hidden = true;
  grid.children[firstPageSize].focus();
};
document.addEventListener("play", event => {
  document.querySelectorAll("video").forEach(v => { if (v !== event.target) v.pause(); });
}, true);

const heroVideo = el("heroVideo");
const motion = window.matchMedia("(prefers-reduced-motion: reduce)");
if (!motion.matches && !document.hidden && !window.location.hash) {
  heroVideo.play().catch(() => {});
}
motion.addEventListener("change", event => {
  if (event.matches) heroVideo.pause();
});
document.addEventListener("visibilitychange", () => {
  if (document.hidden) document.querySelectorAll("video").forEach(video => video.pause());
});
