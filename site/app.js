(function () {
  'use strict';
  const { MODEL, PETS, Score } = globalThis;
  const $ = (s) => document.querySelector(s);
  const GOAL = 250; // example care goal per pet
  const KEY = 'longest-wait-test-pledges';
  const money = (n) => Score.CURRENCY + Math.round(n).toLocaleString('en-US');
  const pct = (p) => Math.round(p * 100) + '%';

  let pledges = {};
  try { pledges = JSON.parse(localStorage.getItem(KEY)) || {}; } catch { /* private mode: keep in memory */ }
  let filter = 0;

  const el = (tag, props = {}, ...kids) => {
    const node = Object.assign(document.createElement(tag), props);
    node.append(...kids);
    return node;
  };

  function avatar(pet) {
    const hue = [...pet.name].reduce((h, c) => (h * 31 + c.charCodeAt(0)) % 360, 7);
    const ears = pet.Type === 2
      ? '<path d="M22 40 L20 10 L44 28 Z M78 40 L80 10 L56 28 Z"/>'
      : '<ellipse cx="22" cy="45" rx="12" ry="24" transform="rotate(20 22 45)"/><ellipse cx="78" cy="45" rx="12" ry="24" transform="rotate(-20 78 45)"/>';
    const box = el('div', { className: 'avatar' });
    box.innerHTML = `<svg viewBox="0 0 100 100" aria-hidden="true"><g fill="hsl(${hue} 45% 45%)">${ears}</g>` +
      `<circle cx="50" cy="55" r="32" fill="hsl(${hue} 55% 68%)"/><circle cx="39" cy="50" r="4"/><circle cx="61" cy="50" r="4"/>` +
      '<path d="M45 62 h10 l-5 6 Z"/><path d="M50 68 q-6 8 -12 2 M50 68 q6 8 12 2" fill="none" stroke="#000" stroke-width="2"/></svg>';
    return box;
  }

  const ageText = (m) => (m < 12 ? `${m} month${m === 1 ? '' : 's'}` : `${Math.floor(m / 12)} year${m < 24 ? '' : 's'}`);

  function renderBoard() {
    const ranked = PETS.map((pet) => ({ pet, p: Score.predict(MODEL, Score.boardView(MODEL, pet)) }))
      .filter(({ pet }) => !filter || pet.Type === filter).sort((a, b) => b.p - a.p);
    $('#cards').replaceChildren(...ranked.map(({ pet, p }) => {
      const raised = (pledges[pet.id] || {}).total || 0;
      const facts = `${pet.Type === 2 ? 'Cat' : 'Dog'} · ${ageText(pet.Age)} · ${['', 'small', 'medium', 'large', 'extra large'][pet.MaturitySize]}`;
      const why = Score.reasons(MODEL, Score.boardView(MODEL, pet));
      return el('li', { className: 'card' },
        avatar(pet),
        el('h3', { textContent: pet.name }),
        el('p', { className: 'facts', textContent: facts }),
        el('p', { className: 'risk' }, el('strong', { textContent: pct(p) }), ' chance of still waiting after 100 days'),
        el('meter', { min: 0, max: 1, value: p, low: 0.3, high: 0.55, optimum: 0 }),
        el('ul', { className: 'chips' }, ...(why.length ? why : ['No strong risk factors']).map((t) => el('li', { textContent: t }))),
        el('p', { className: 'goal', textContent: `${money(raised)} of ${money(GOAL)} care goal (test)` }),
        el('progress', { max: GOAL, value: Math.min(raised, GOAL) }),
        el('div', { className: 'amounts' }, ...Score.AMOUNTS.map((a) => {
          const b = el('button', { type: 'button', textContent: money(a) });
          b.setAttribute('aria-label', `Sponsor ${pet.name} with ${money(a)}`);
          b.addEventListener('click', () => openPledge(pet, a));
          return b;
        })));
    }));
    const total = Object.values(pledges).reduce((s, v) => s + v.total, 0);
    $('#total').textContent = total ? `You have sponsored ${money(total)} in test money.` : '';
  }

  const dialog = $('#confirm');
  let pending = null;
  function openPledge(pet, amount) {
    pending = { pet, amount };
    $('#confirm-title').textContent = `Sponsor ${pet.name} with ${money(amount)}?`;
    const check = Score.pledge(pledges, pet.id, amount, new Date().toISOString().slice(0, 10));
    $('#confirm-error').textContent = check.error || '';
    dialog.querySelector('[value="ok"]').disabled = Boolean(check.error);
    dialog.showModal();
  }
  // Record on the button itself: the dialog's close event can arrive after a quick next click.
  dialog.querySelector('[value="ok"]').addEventListener('click', () => {
    if (!pending) return;
    const out = Score.pledge(pledges, pending.pet.id, pending.amount, new Date().toISOString().slice(0, 10));
    pending = null;
    if (out.error) return;
    pledges = out.state;
    try { localStorage.setItem(KEY, JSON.stringify(pledges)); } catch { /* keep in memory */ }
    renderBoard();
  });

  document.querySelectorAll('[data-filter]').forEach((b) => b.addEventListener('click', () => {
    filter = Number(b.dataset.filter);
    document.querySelectorAll('[data-filter]').forEach((o) => o.setAttribute('aria-pressed', String(o === b)));
    renderBoard();
  }));

  function renderScore() {
    const f = $('#form').elements;
    const pet = {
      Type: +f.Type.value, Age: +f.Age.value, Gender: +f.Gender.value, MaturitySize: +f.MaturitySize.value,
      FurLength: +f.FurLength.value, Breed: +f.Breed.value, SecondBreed: +f.SecondBreed.checked,
      Health: f.Unwell.checked ? 2 : 1, Quantity: +f.Quantity.value, PhotoAmt: +f.PhotoAmt.value,
      DescriptionLength: f.Description.value.length,
    };
    const list = (id, items, empty) => $(id).replaceChildren(...(items.length ? items : [empty]).map((t) => el('li', { textContent: t })));
    $('#risk').textContent = pct(Score.predict(MODEL, pet));
    list('#why', Score.reasons(MODEL, pet, 4), 'No strong risk factors');
    list('#tips', Score.listingTips(MODEL, pet).map((t) => `${t.text}: about ${Math.round(t.drop * 100)} points lower`), 'The listing already covers these');
  }
  $('#form').addEventListener('input', renderScore);
  $('#form').addEventListener('submit', (e) => e.preventDefault());

  function renderFunds() {
    const f = $('#calc').elements;
    const shown = { visitors: (+f.visitors.value).toLocaleString('en-US'), share: f.share.value + '%', amount: money(+f.amount.value) };
    for (const [name, text] of Object.entries(shown)) f[name].nextElementSibling.textContent = text;
    const out = Score.afterFees(f.visitors.value * (f.share.value / 100), +f.amount.value);
    $('#raised').textContent = money(out.net);
    $('#fees').textContent = `${money(out.gross)} given, less ${money(out.fees)} in payment fees (${Math.round(100 * out.fees / out.gross)}%).`;
  }
  $('#calc').addEventListener('input', renderFunds);

  if (!MODEL.synthetic) {
    $('#banner').textContent = 'Prototype with made-up pets. Payments are simulated and no money moves. The model was trained on past PetFinder.my listings.';
    $('#made-up').remove();
  }

  const m = MODEL.metrics;
  const row = (cells, head) => el('tr', {}, ...cells.map((t, i) => el(head || i === 0 ? 'th' : 'td', { textContent: t, scope: head ? 'col' : 'row' })));
  $('#metrics').replaceChildren(...[
    ['Listings used to build / held back for the final check', `${m.rows_dev.toLocaleString('en-US')} / ${m.rows_test.toLocaleString('en-US')}`],
    ['Ranking quality on held-back rescuers (AUC, 0.5 is a coin flip)', m.auc.toFixed(3)],
    ['Same, cross-checked while building', `${m.auc_dev.toFixed(3)} (${m.auc_low.toFixed(2)} to ${m.auc_high.toFixed(2)} across 5 parts)`],
    ['First version, a straight-line model', m.auc_first_version.toFixed(3)],
    ['Sponsor board, which ignores photos and description', m.auc_board.toFixed(3)],
    ['Photo count alone', m.auc_photos_only.toFixed(3)],
    ['Error (log loss) against guessing the average', `${m.log_loss.toFixed(3)} against ${m.log_loss_baseline.toFixed(3)}`],
    ['Still waiting: top fifth ranked, against all', `${pct(m.top_fifth_rate)} against ${pct(m.base_rate)}`],
  ].map((cells) => row(cells)));
  $('#fifths').replaceChildren(row(['Group', 'Estimated', 'Still waiting'], true),
    ...m.fifths.map(([guess, actual], i) => row([['Highest fifth', 'Second', 'Third', 'Fourth', 'Lowest fifth'][i], pct(guess), pct(actual)])));

  renderBoard();
  renderScore();
  renderFunds();
})();
