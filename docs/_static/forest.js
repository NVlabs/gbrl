// Draw the policy's route at pixel resolution. The same seed keeps the scenery
// stable across renders and screen sizes.
(() => {
  const canvas = document.querySelector('.forest');
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  const { width, height } = canvas;
  let seed = 173;
  function random(n) {
    seed = (Math.imul(1664525, seed) + 1013904223) >>> 0;
    return Math.floor(seed / 4294967296 * n);
  }
  function rect(x, y, w, h, color) {
    ctx.fillStyle = color;
    ctx.fillRect(Math.round(x), Math.round(y), Math.round(w), Math.round(h));
  }
  function gradient(top, bottom, colors) {
    const g = ctx.createLinearGradient(0, top, 0, bottom);
    colors.forEach((color, i) => g.addColorStop(i / (colors.length - 1), color));
    return g;
  }
  function disc(x, y, radius, color) {
    for (let i = -radius; i <= radius; i++) {
      const r = Math.round(Math.sqrt(radius * radius - i * i));
      rect(x - r, y + i, r * 2 + 1, 1, color);
    }
  }
  function star(x, y, color) {
    rect(x - 1, y, 3, 1, color);
    rect(x, y - 2, 1, 5, color);
  }

  // Evening sky, moon and thin banks of cloud.
  rect(0, 0, width, height, gradient(4, 150, ['#081c19', '#0d3931', '#288161', '#bddd83']));
  const light = ctx.createRadialGradient(231, 53, 16, 231, 53, 95);
  light.addColorStop(0, '#efffa647');
  light.addColorStop(1, '#9cee8b00');
  rect(0, 0, width, height, light);
  for (let i = 0; i < 134; i++) {
    rect(random(width), random(87), 1, 1, ['#b4f4bf77', '#c5e8a43b', '#e8fce2aa'][random(3)]);
  }
  for (const [x, y] of [[149, 32], [187, 62], [277, 25], [315, 45], [211, 18]]) {
    star(x, y, '#d7fbb5');
  }
  disc(231, 53, 23, '#f2ffad0d');
  disc(231, 53, 20, '#f2ffad20');
  disc(231, 53, 17, gradient(35, 70, ['#fffed5', '#fcf7a0', '#ffce75']));
  for (const [x, y] of [[170, 46], [249, 63], [281, 39], [114, 70], [208, 72]]) {
    for (let i = 0; i < 9; i++) rect(x + random(34) - 17, y + random(5), random(29) + 5, 1, '#acdca420');
  }

  // Vary the width and branch spacing by depth to separate the forest layers.
  function pine(x, floor, h, dark, lit) {
    const top = floor - h;
    const trunk = Math.max(1, Math.floor(h / 23));
    rect(x, top, trunk, h, dark);
    for (let y = 3; y < h * .88; y++) {
      const tier = (y % Math.ceil(h * .16)) / (h * .16);
      const span = (y * .19 + 1) * (.5 + tier * .65);
      const left = Math.max(1, Math.round(span + random(3) - 1));
      const right = Math.max(1, Math.round(span + random(3) - 1));
      rect(x - left, top + y, left + right + trunk, 1, dark);
      if (lit && random(4)) {
        const dx = x < 230 ? right + trunk - 2 : -left;
        rect(x + dx, top + y, 2 + random(2), 1, lit);
      }
    }
  }
  function ridge(knots, color, treeHeight) {
    let drift = 0;
    for (let i = 1; i < knots.length; i++) {
      const [x0, y0] = knots[i - 1], [x1, y1] = knots[i];
      for (let x = x0; x < x1; x++) {
        drift = drift * .88 + random(3) - 1;
        const y = Math.round(y0 + (y1 - y0) * (x - x0) / (x1 - x0) + drift);
        rect(x, y, 1, height - y, color);
        if (treeHeight && random(3) === 0) pine(x, y + 4, 7 + random(treeHeight), color);
      }
    }
  }
  ridge([[0, 75], [125, 70], [155, 88], [192, 60], [226, 88], [266, 65], [310, 89], [360, 61]],
        gradient(63, 118, ['#3b886b', '#9ed581']), 0);
  ridge([[0, 90], [141, 87], [187, 113], [246, 95], [289, 72], [360, 97]],
        gradient(75, 135, ['#226252', '#70b876']), 9);
  ridge([[0, 95], [112, 84], [182, 125], [233, 138], [309, 101], [360, 85]],
        gradient(82, 161, ['#11423b', '#41996b']), 22);
  ridge([[0, 110], [114, 115], [168, 147], [197, 154], [238, 156], [306, 142], [360, 121]],
        gradient(101, 186, ['#0b332b', '#1c674f']), 31);
  rect(0, 160, width, height - 160, gradient(160, height, ['#439775', '#0a2a24', '#081c19']));
  for (let i = 0; i < 220; i++) {
    const y = 160 + random(38);
    rect(125 + random(175), y, 2 + random(12), 1, y < 179 ? '#bcffbe40' : '#06211c55');
  }
  pine(95, 150, 85, '#102f28', '#1b5842');
  pine(111, 153, 47, '#10392b', '#378455');
  pine(343, 127, 98, '#092a23', '#17563e');
  pine(324, 109, 53, '#0e392d', '#266344');

  // Grass, rock strata and hanging vines at each reachable surface.
  function ledge(left, right, y) {
    for (let x = left; x < right; x += 3) {
      const edge = Math.min(right - x, x - left);
      const bottom = y + 13 + Math.min(72, edge * 2) + random(9);
      rect(x, y, 3, bottom - y, '#0a261e');
      rect(x, y + 4, 3, random(11) + 3, '#38643b');
      rect(x, y + 2, 3, random(5) + 2, '#6b9637');
      for (let j = y + 11; j < bottom - 4; j += 5) {
        if (random(2)) rect(x, j, 3, 2 + random(4), ['#17362a', '#254833', '#102d25'][random(3)]);
      }
      rect(x, y, 3, 3, '#92cd44');
      rect(x, y - random(2), 3, 2, '#cdf668');
      if (!random(3)) rect(x, y - 2 - random(2), 1, 3, '#91cf45');
      if (!random(5)) {
        const length = 10 + random(25);
        rect(x, y + 3, 1, length, '#4b8d3d');
        for (let k = 4; k < length; k += 4) rect(x + random(3) - 1, y + k, 2, 2, '#78ab40');
      }
    }
  }
  ledge(0, 153, 150);
  ledge(187, 226, 128);
  ledge(264, 360, 106);
  for (const [x, y] of [[117, 146], [149, 147], [189, 124], [220, 125], [274, 103], [306, 102]]) {
    rect(x, y, 1, 4, '#69af47');
    rect(x - 1, y - 1, 3, 2, '#ffcb53');
  }

  // Parabolic jumps from the agent to the flag.
  function jump(x0, y0, x1, y1, rise) {
    for (let i = 1; i < 16; i++) {
      const t = i / 16;
      const x = x0 + t * (x1 - x0);
      const y = y0 + t * (y1 - y0) - 4 * rise * t * (1 - t);
      rect(x, y, 2, 2, '#efffbb');
    }
  }
  jump(137, 140, 206, 126, 31);
  jump(206, 126, 287, 104, 36);
  for (const [x, y] of [[175, 102], [249, 79]]) {
    disc(x, y, 9, '#ffe37722');
    for (let i = -6; i <= 6; i++) {
      const w = 4 - Math.floor(Math.abs(i) * .66);
      rect(x - w, y + i, w + 1, 1, '#ffeb72');
      rect(x + 1, y + i, w, 1, '#ffac36');
    }
    rect(x - 1, y - 2, 2, 4, '#fffce1');
  }
  rect(291, 70, 2, 36, '#efffce');
  rect(290, 68, 4, 4, '#fff6a3');
  rect(293, 73, 11, 12, '#ffcf46');
  rect(304, 75, 9, 12, '#ffac36');
  rect(287, 103, 10, 3, '#d8df99');

  // A small two-tone robot, facing the next reward.
  const sprite = [
    '     yy         ',
    '     yy         ',
    '      w         ',
    '   wwwwwwwwwww  ',
    '  wwwwhhhhhhhhw ',
    '  wwwddddddddddw',
    ' gwwwddggdddggdw',
    ' gwwwddggdddggdw',
    '  swwddddddddddw',
    '  ssswwwwwwwwww ',
    '     sssssss    ',
    '   wwgggggggww  ',
    '  whwswwwwwwsw  ',
    '  sswswwggwwss  ',
    '     sssssss    ',
    '     dd  dd     ',
    '    www  www    ',
  ];
  const colors = { y: '#ffd04e', w: '#f6ffe3', s: '#96c4ac', h: '#d2edd6', g: '#bdff4d', d: '#041e19' };
  sprite.forEach((row, j) => [...row].forEach((c, i) => {
    if (colors[c]) rect(118 + i * 2, 115 + j * 2, 2, 2, colors[c]);
  }));
  ridge([[0, 157], [95, 168], [145, 188], [212, 211], [284, 182], [360, 138]], '#081c19', 20);
  pine(318, 211, 89, '#081c19', '#11352a');
  pine(69, 186, 134, '#081c19', '#0f372a');
})();
