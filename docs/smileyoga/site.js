// Helpers shared by every page. Asha never needs to edit this file.

// 1. Old single-page links (e.g. .../smileyoga/#updates) go to the new pages
const OLD_LINKS = { "#updates": "updates.html", "#workshop": "deskasana.html", "#contact": "contact.html",
                    "#about": "about.html", "#services": "classes.html" };
if (OLD_LINKS[location.hash] && /\/(index\.html)?$/.test(location.pathname)) {
  location.replace(OLD_LINKS[location.hash]);
}

// 2. Footer year
document.querySelectorAll("#year").forEach(el => el.textContent = new Date().getFullYear());

// 3. Phone menu (the two-line button)
const menuBtn = document.querySelector(".menu-btn");
const menu = document.getElementById("menu");
if (menuBtn && menu) {
  menuBtn.addEventListener("click", () => {
    const open = menu.classList.toggle("open");
    menuBtn.setAttribute("aria-expanded", open);
  });
}

// 4. Quick enquiry form: builds a WhatsApp message (nothing is stored)
const form = document.getElementById("enquiry");
if (form) {
  form.addEventListener("submit", e => {
    e.preventDefault();
    const f = new FormData(form);
    const text = `Hello Asha, I'm ${f.get("name")}. I'm interested in: ${f.get("topic")}.` +
                 (f.get("msg") ? `\n${f.get("msg")}` : "");
    window.open("https://wa.me/919342113730?text=" + encodeURIComponent(text), "_blank", "noopener");
  });
}

// 5. Gentle fade-in as sections scroll into view
if ("IntersectionObserver" in window) {
  const io = new IntersectionObserver(entries => entries.forEach(en => {
    if (en.isIntersecting) { en.target.classList.add("show"); io.unobserve(en.target); }
  }), { threshold: 0.08 });
  document.querySelectorAll("main section:not(.hero):not(.page-head) .wrap > *").forEach(el => {
    el.classList.add("reveal"); io.observe(el);
  });
}
