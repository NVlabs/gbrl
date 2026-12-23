for (const toggle of document.querySelectorAll('[aria-controls]')) {
  const target = document.getElementById(toggle.getAttribute('aria-controls'));
  function setOpen(open) {
    toggle.setAttribute('aria-expanded', String(open));
    target.classList.toggle('open', open);
  }
  toggle.addEventListener('click', () => setOpen(!target.classList.contains('open')));
  document.addEventListener('click', event => {
    if (!toggle.contains(event.target)) setOpen(false);
  });
  document.addEventListener('keydown', event => {
    if (event.key === 'Escape' && target.classList.contains('open')) {
      setOpen(false);
      toggle.focus();
    }
  });
}

// Native image viewing keeps pinch-to-zoom available on small screens.
for (const plot of document.querySelectorAll('.gradient-plot')) {
  if (plot.closest('a')) continue;
  const link = document.createElement('a');
  link.className = 'plot-link';
  link.href = plot.src;
  link.target = '_blank';
  link.rel = 'noopener';
  link.title = 'Open full-size plot in a new tab';
  plot.replaceWith(link);
  link.append(plot);
}

for (const group of document.querySelectorAll('.switch')) {
  const options = group.querySelectorAll('button');
  function select(option) {
    for (const button of options) {
      button.setAttribute('aria-pressed', String(button === option));
    }
  }
  select(group.querySelector('[aria-pressed="true"]'));
  for (const option of options) {
    option.addEventListener('click', () => {
      select(option);
      if (option.dataset.package) {
        document.getElementById('command').textContent = 'pip install ' + option.dataset.package;
        clearFeedback();
      }
    });
  }
}

// Selecting the text still works when the browser blocks clipboard access on file://.
async function copyText(element) {
  try {
    await navigator.clipboard.writeText(element.textContent);
    return true;
  } catch {
    window.getSelection().selectAllChildren(element);
    return false;
  }
}

const copy = document.querySelector('.copy');
const feedback = document.querySelector('.command [role=status]');
let timer;
function clearFeedback() {
  clearTimeout(timer);
  copy.classList.remove('done');
  feedback.textContent = '';
}

copy?.addEventListener('click', async () => {
  const command = document.getElementById('command');
  clearFeedback();
  const copied = await copyText(command);
  copy.classList.toggle('done', copied);
  feedback.textContent = copied ? 'Copied' : 'Use Ctrl+C or ⌘C';
  timer = setTimeout(clearFeedback, 2200);
});

for (const block of document.querySelectorAll('.article [class^="highlight-"] .highlight, .citations .highlight')) {
  const code = block.querySelector('pre');
  if (!code) continue;
  const button = document.createElement('button');
  button.className = 'copy-code';
  button.textContent = 'Copy';
  button.setAttribute('aria-live', 'polite');
  let reset;
  button.addEventListener('click', async () => {
    clearTimeout(reset);
    button.textContent = await copyText(code) ? 'Copied' : 'Use Ctrl+C or ⌘C';
    reset = setTimeout(() => { button.textContent = 'Copy'; }, 2200);
  });
  block.append(button);
}

// A load sensor sets the priority. The map determines which route satisfies it.
for (const demo of document.querySelectorAll('.fork-demo')) {
  const find = selector => demo.querySelector(selector);
  function updateFork() {
    const loaded = find('[name=load]').value === '1';
    const iceAbove = find('[name=ice]').value === '1';
    const waitBelow = find('[name=queue]').value === '1';
    const preferUpper = iceAbove !== loaded;
    const side = preferUpper ? 'upper' : 'lower';
    const savings = iceAbove === waitBelow ? 3 : 1;
    const delay = savings === 1 ? '1 second' : '3 seconds';
    const route = loaded
      ? `Take the ${side} route. The bridge takes ${delay} longer, but the crate is safe.`
      : `Take the ${side} route. The ice saves ${delay}.`;
    const priority = loaded ? 'Label 1 · Protect the crate' : 'Label 0 · Save time';
    find('.crate').style.display = loaded ? '' : 'none';
    find('.bridges').setAttribute('transform', iceAbove ? '' : 'translate(0 316) scale(1 -1)');
    for (const place of ['upper', 'lower']) {
      const icy = (place === 'upper') === iceAbove;
      const wait = (place === 'lower') === waitBelow;
      find('.' + place + '-time').textContent =
        `${icy ? 'Ice' : 'Bridge'} · ${(icy ? 4 : 6) + Number(wait)} s`;
      const track = find('.' + place + '-track');
      track.setAttribute('stroke', place === side ? '#08704e' : '#93a8a4');
      track.setAttribute('stroke-width', place === side ? 9 : 6);
    }
    // GBT and Split-RL logits after the first tree in examples/split.py.
    const logits = [loaded ? 0 : (iceAbove ? 0.25 : -0.25), preferUpper ? 0.5 : -0.5];
    find('.fork-odds b').textContent = `Chance of taking the ${side} route after one update`;
    demo.querySelectorAll('output').forEach((value, i) => {
      const preferredLogit = preferUpper ? logits[i] : -logits[i];
      value.textContent = (100 / (1 + Math.exp(-preferredLogit))).toFixed(1) + '%';
    });
    find('strong').textContent = priority;
    find('figcaption span').textContent = route;
    find('svg').setAttribute('aria-label', `${find('.upper-time').textContent} above, ${find('.lower-time').textContent} below.`);
  }
  demo.addEventListener('change', updateFork);
  updateFork();
}
