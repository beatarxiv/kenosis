// The site and example work without JavaScript. These buttons save a selection.
for (const button of document.querySelectorAll("[data-copy]")) {
  const target = document.getElementById(button.dataset.copy);
  if (!target) continue;
  const original = button.textContent;
  let timer;
  button.hidden = false;
  button.addEventListener("click", async () => {
    clearTimeout(timer);
    try {
      await navigator.clipboard.writeText(target.textContent.trim());
      button.textContent = "Copied ✓";
    } catch {
      // Keep a visible manual path when clipboard permissions are denied.
      const details = target.closest("details");
      if (details) details.open = true;
      const selection = window.getSelection();
      const range = document.createRange();
      range.selectNodeContents(target);
      selection.removeAllRanges();
      selection.addRange(range);
      target.scrollIntoView({block: "nearest"});
      button.textContent = "Select and copy";
    }
    timer = setTimeout(() => { button.textContent = original; }, 2300);
  });
}
