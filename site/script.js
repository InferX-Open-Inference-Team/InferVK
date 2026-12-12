/* InferVK site — theme, sticky nav, mobile menu, tabs, copy.
   No dependencies; every feature degrades to a working static page. */
(function () {
  "use strict";

  var root = document.documentElement;
  var themeBtn = document.getElementById("theme-btn");
  var meta = document.querySelector('meta[name="theme-color"]');

  /* --- theme ------------------------------------------------------------- */

  function applyTheme(theme) {
    var dark = theme === "dark";
    root.setAttribute("data-theme", theme);
    if (meta) meta.setAttribute("content", dark ? "#1b1b1b" : "#ffffff");
    if (themeBtn) {
      themeBtn.setAttribute("aria-pressed", String(dark));
      themeBtn.setAttribute("aria-label", dark ? "Switch to light theme" : "Switch to dark theme");
    }
  }

  var stored = null;
  try { stored = localStorage.getItem("infervk-theme"); } catch (e) { /* private mode */ }
  var prefersDark = window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches;
  applyTheme(stored || (prefersDark ? "dark" : "light"));

  if (themeBtn) {
    themeBtn.addEventListener("click", function () {
      var next = root.getAttribute("data-theme") === "dark" ? "light" : "dark";
      applyTheme(next);
      try { localStorage.setItem("infervk-theme", next); } catch (e) { /* ignore */ }
    });
  }

  /* --- sticky nav hairline ------------------------------------------------ */

  var nav = document.getElementById("nav");
  if (nav) {
    var onScroll = function () { nav.classList.toggle("is-stuck", window.scrollY > 8); };
    onScroll();
    window.addEventListener("scroll", onScroll, { passive: true });
  }

  /* --- mobile menu -------------------------------------------------------- */

  var menuBtn = document.getElementById("menu-btn");
  var mobileNav = document.getElementById("mobile-nav");

  function setMenu(open) {
    if (!menuBtn || !mobileNav) return;
    menuBtn.setAttribute("aria-expanded", String(open));
    menuBtn.setAttribute("aria-label", open ? "Close menu" : "Open menu");
    mobileNav.setAttribute("data-open", String(open));
    mobileNav.hidden = !open;
  }

  if (menuBtn && mobileNav) {
    setMenu(false);
    menuBtn.addEventListener("click", function () {
      setMenu(menuBtn.getAttribute("aria-expanded") !== "true");
    });
    mobileNav.addEventListener("click", function (event) {
      if (event.target.closest("a")) setMenu(false);
    });
    document.addEventListener("keydown", function (event) {
      if (event.key === "Escape" && menuBtn.getAttribute("aria-expanded") === "true") {
        setMenu(false);
        menuBtn.focus();
      }
    });
    window.addEventListener("resize", function () {
      if (window.innerWidth > 900) setMenu(false);
    });
  }

  /* --- copy the rerun command --------------------------------------------- */

  var copyBtn = document.getElementById("copy-btn");
  var copyLabel = document.getElementById("copy-label");
  var copySource = document.getElementById("copy-source");

  if (copyBtn && copySource) {
    var reset = null;
    var done = function () {
      copyBtn.classList.add("is-copied");
      if (copyLabel) copyLabel.textContent = "Copied";
      window.clearTimeout(reset);
      reset = window.setTimeout(function () {
        copyBtn.classList.remove("is-copied");
        if (copyLabel) copyLabel.textContent = "Copy the rerun command";
      }, 1600);
    };
    var fallback = function (text) {
      var area = document.createElement("textarea");
      area.value = text;
      area.setAttribute("readonly", "");
      area.style.position = "fixed";
      area.style.opacity = "0";
      document.body.appendChild(area);
      area.select();
      try { document.execCommand("copy"); done(); } catch (e) { /* leave the label alone */ }
      document.body.removeChild(area);
    };

    copyBtn.addEventListener("click", function () {
      var text = copySource.textContent.trim();
      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(text).then(done, function () { fallback(text); });
      } else {
        fallback(text);
      }
    });
  }

  /* --- front-end tabs ----------------------------------------------------- */

  var tablist = document.querySelector(".tablist");
  if (tablist) {
    var tabs = Array.prototype.slice.call(tablist.querySelectorAll('[role="tab"]'));

    function selectTab(tab, focus) {
      tabs.forEach(function (item) {
        var selected = item === tab;
        item.setAttribute("aria-selected", String(selected));
        item.tabIndex = selected ? 0 : -1;
        var panel = document.getElementById(item.getAttribute("aria-controls"));
        if (panel) panel.hidden = !selected;
      });
      if (focus) tab.focus();
    }

    tabs.forEach(function (tab, index) {
      tab.addEventListener("click", function () { selectTab(tab, false); });
      tab.addEventListener("keydown", function (event) {
        var next = null;
        if (event.key === "ArrowRight") next = tabs[(index + 1) % tabs.length];
        else if (event.key === "ArrowLeft") next = tabs[(index - 1 + tabs.length) % tabs.length];
        else if (event.key === "Home") next = tabs[0];
        else if (event.key === "End") next = tabs[tabs.length - 1];
        if (next) {
          event.preventDefault();
          selectTab(next, true);
        }
      });
    });
  }
})();
