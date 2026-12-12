/* InferVK landing page — a single theme toggle. No dependencies. */
(function () {
  "use strict";

  var root = document.documentElement;
  var btn = document.getElementById("theme-btn");
  var meta = document.querySelector('meta[name="theme-color"]');

  function apply(theme) {
    root.setAttribute("data-theme", theme);
    if (meta) meta.setAttribute("content", theme === "dark" ? "#101010" : "#ffffff");
    if (btn) btn.setAttribute("aria-pressed", String(theme === "dark"));
  }

  var saved = null;
  try { saved = localStorage.getItem("infervk-theme"); } catch (e) {}
  var prefersDark = window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches;
  apply(saved || (prefersDark ? "dark" : "light"));

  if (btn) {
    btn.addEventListener("click", function () {
      var next = root.getAttribute("data-theme") === "dark" ? "light" : "dark";
      apply(next);
      try { localStorage.setItem("infervk-theme", next); } catch (e) {}
    });
  }
})();
