// Reads updates.md and shows each "## date | title" block.
// Asha only edits updates.md, never this file.
// On the Home page (data-limit="1") only the newest update is shown.

const PAGE_SIZE = 5;
const MONTHS = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"];

function escapeHtml(s) {
  return s.replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}
// "**bold**" -> bold (after escaping, so it is safe)
function inline(s) { return escapeHtml(s).replace(/\*\*(.+?)\*\*/g, "<b>$1</b>"); }

function renderBody(lines) {
  let html = "", inList = false;
  for (const raw of lines) {
    const line = raw.trim();
    if (line.startsWith("- ")) {
      if (!inList) { html += "<ul>"; inList = true; }
      html += "<li>" + inline(line.slice(2)) + "</li>";
    } else {
      if (inList) { html += "</ul>"; inList = false; }
      if (line) html += "<p>" + inline(line) + "</p>";
    }
  }
  return html + (inList ? "</ul>" : "");
}

function describeDate(iso) {
  const m = iso.match(/^(\d{4})-(\d{1,2})-(\d{1,2})$/);
  if (!m) return { day: "·", mon: "", label: iso, ago: "" };
  const d = new Date(+m[1], +m[2] - 1, +m[3]);
  const today = new Date(); today.setHours(0, 0, 0, 0);
  const diff = Math.round((today - d) / 86400000);
  const ago = diff === 0 ? "Today" : diff === 1 ? "Yesterday" : diff > 1 && diff < 7 ? diff + " days ago" : "";
  const label = d.toLocaleDateString("en-GB", { weekday: "long", day: "numeric", month: "long", year: "numeric" });
  return { day: String(+m[3]), mon: MONTHS[+m[2] - 1] + " " + m[1].slice(2), label, ago };
}

function card(u, i) {
  const d = describeDate(u.date);
  return `
    <article class="update">
      <div class="day"><b>${d.day}</b><small>${d.mon}</small></div>
      <div>
        <div class="meta">${escapeHtml(d.label)}${d.ago ? " · " + d.ago : ""}${i === 0 ? '<span class="badge">Latest</span>' : ""}</div>
        <h3>${inline(u.title)}</h3>
        ${renderBody(u.body)}
      </div>
    </article>`;
}

const list = document.getElementById("update-list");
if (list) {
  const limit = +list.dataset.limit || 0;
  fetch("updates.md", { cache: "no-store" })
    .then(r => { if (!r.ok) throw new Error(r.status); return r.text(); })
    .then(text => {
      const clean = text.replace(/<!--[\s\S]*?-->/g, "");          // hide the template
      const items = clean.split(/^## /m).slice(1).map(block => {
        const [heading, ...rest] = block.split("\n");
        const [date, ...titleParts] = heading.split("|");
        return { date: date.trim(), title: titleParts.join("|").trim(), body: rest };
      }).sort((a, b) => b.date.localeCompare(a.date));              // newest first

      if (!items.length) { list.innerHTML = '<p class="muted">No updates yet.</p>'; return; }
      if (limit) { list.innerHTML = items.slice(0, limit).map(card).join(""); return; }

      const meta = document.getElementById("update-meta");
      if (meta) meta.textContent = `${items.length} update${items.length > 1 ? "s" : ""} so far`;
      const more = document.getElementById("more-btn");
      let shown = 0;
      const showMore = () => {
        list.insertAdjacentHTML("beforeend", items.slice(shown, shown + PAGE_SIZE).map((u, k) => card(u, shown + k)).join(""));
        shown += PAGE_SIZE;
        if (more) more.hidden = shown >= items.length;
      };
      list.innerHTML = "";
      showMore();
      if (more) more.addEventListener("click", showMore);
    })
    .catch(() => {
      list.innerHTML = '<p class="muted">Updates could not be loaded. (If you opened this file from your computer, use the live website link instead.)</p>';
    });
}
