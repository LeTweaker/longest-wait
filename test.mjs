import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import './site/data.js';
import './site/score.js';

const { MODEL, PETS, Score } = globalThis;

test('the page scores exactly like the Python model', () => {
  const rows = JSON.parse(readFileSync(new URL('./parity.json', import.meta.url), 'utf8'));
  assert.ok(rows.length >= 200);
  for (const { pet, p } of rows) assert.ok(Math.abs(Score.predict(MODEL, pet) - p) < 1e-9, JSON.stringify(pet));
});

test('every demo pet gets a probability', () => {
  for (const pet of PETS) {
    const p = Score.predict(MODEL, pet);
    assert.ok(p > 0 && p < 1, pet.name);
  }
});

test('more photos or a longer description never raise the estimate', () => {
  for (const pet of PETS) {
    let last = 1;
    for (let photos = 0; photos <= 12; photos++) {
      const p = Score.predict(MODEL, { ...pet, PhotoAmt: photos });
      assert.ok(p <= last + 1e-12, `${pet.name} at ${photos} photos`);
      last = p;
    }
    last = 1;
    for (let length = 0; length <= 2000; length += 100) {
      const p = Score.predict(MODEL, { ...pet, DescriptionLength: length });
      assert.ok(p <= last + 1e-12, `${pet.name} at ${length} characters`);
      last = p;
    }
    for (const tip of Score.listingTips(MODEL, pet)) assert.ok(tip.drop >= 0.01);
  }
});

test('vet care is not part of the model, so it cannot change an estimate', () => {
  assert.ok(!MODEL.facts.some((k) => /vaccinat|steril|deworm/i.test(k)));
  for (const pet of PETS) {
    const p = Score.predict(MODEL, pet);
    for (const care of [1, 2, 3]) assert.equal(Score.predict(MODEL, { ...pet, Vaccinated: care, Sterilized: care, Dewormed: care }), p);
  }
});

test('a pet that matches the typical listing has no listed reasons', () => {
  const typical = Object.fromEntries(MODEL.facts.map((k, j) => [k, MODEL.typical[j]]));
  assert.deepEqual(Score.reasons(MODEL, typical, 14), []);
});

test('the sponsor board cannot be moved by photos or description length', () => {
  for (const pet of PETS) {
    const p = Score.predict(MODEL, Score.boardView(MODEL, pet));
    for (const change of [{ PhotoAmt: 0 }, { PhotoAmt: 12 }, { DescriptionLength: 0 }, { DescriptionLength: 2000 }]) {
      assert.equal(Score.predict(MODEL, Score.boardView(MODEL, { ...pet, ...change })), p);
    }
    assert.ok(!Score.reasons(MODEL, Score.boardView(MODEL, pet), 11).some((t) => /photo|description/i.test(t)));
  }
});

test('payment fees: 3% plus 1 per payment', () => {
  const out = Score.afterFees(16, 20);
  assert.equal(out.gross, 320);
  assert.ok(Math.abs(out.fees - 25.6) < 1e-9 && Math.abs(out.net - 294.4) < 1e-9);
});

test('pledges take listed amounts only and stop at the daily cap', () => {
  assert.ok(Score.pledge({}, 'a', 7, 'd1').error);
  assert.ok(Score.pledge({}, 'a', -5, 'd1').error);
  let state = {};
  for (let i = 0; i < 4; i++) state = Score.pledge(state, 'a', 50, 'd1').state;
  assert.equal(state.a.total, 200);
  assert.ok(Score.pledge(state, 'a', 10, 'd1').error);
  assert.equal(Score.pledge(state, 'a', 10, 'd2').state.a.total, 210);
});
