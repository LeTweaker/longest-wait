// Scoring and pledge rules shared by the page and the tests. The model is the boosted trees exported by train.py.
(function (g) {
  'use strict';
  // Malaysian ringgit. Change these four lines to use the page in another country.
  const CURRENCY = 'RM';
  const AMOUNTS = [10, 20, 50];
  const DAILY_CAP = 200; // per pet, per browser. A real service must enforce this on a server.
  const FEE = { rate: 0.03, fixed: 1 }; // assumed card or online-banking fee per payment

  // Sum of tree outputs, in log-odds. Go left when the fact's value is at or below the threshold.
  function logit(m, pet) {
    const x = m.facts.map((k) => Number(pet[k] || 0));
    let z = m.base;
    for (const t of m.trees) {
      let i = 0;
      while (t.f[i] >= 0) i = x[t.f[i]] <= t.t[i] ? t.l[i] : t.r[i];
      z += t.v[i];
    }
    return z;
  }

  const predict = (m, pet) => 1 / (1 + Math.exp(-logit(m, pet)));

  const BREEDS = ['Mixed breed', 'Domestic short hair', 'Domestic medium hair', 'Domestic long hair', 'Tabby'];
  // Each part is swapped as a whole. Species and breed go together: a dog cannot be a domestic short hair.
  const PARTS = [
    [['Type', 'Breed'], (p) => BREEDS[p.Breed] || (p.Type === 2 ? 'Named cat breed' : 'Named dog breed')],
    [['Age'], (p, t) => (p.Age > t.Age ? 'Older pet' : 'Younger pet')],
    [['Gender'], (p) => ['', 'Male', 'Female', 'Mixed-sex group'][p.Gender] || ''],
    [['MaturitySize'], (p, t) => (p.MaturitySize > t.MaturitySize ? 'Larger size' : 'Smaller size')],
    [['FurLength'], (p, t) => (p.FurLength > t.FurLength ? 'Longer fur' : 'Shorter fur')],
    [['SecondBreed'], (p) => (p.SecondBreed ? 'Second breed listed' : 'One breed listed')],
    [['Health'], (p) => (p.Health > 1 ? 'Has a health issue' : 'Healthy')],
    [['Quantity'], (p) => (p.Quantity > 1 ? 'Listed as a group' : 'Listed alone')],
    [['PhotoAmt'], (p, t) => (p.PhotoAmt < t.PhotoAmt ? 'Few photos' : 'Many photos')],
    [['DescriptionLength'], (p, t) => (p.DescriptionLength < t.DescriptionLength ? 'Short description' : 'Long description')],
  ];

  // What raises this pet's estimate, measured by swapping one part at a time for the typical listing's values.
  function reasons(m, pet, count = 3) {
    const typical = Object.fromEntries(m.facts.map((k, j) => [k, m.typical[j]]));
    const own = Object.fromEntries(m.facts.map((k) => [k, Number(pet[k] || 0)]));
    const z = logit(m, own);
    return PARTS.filter(([keys]) => keys.some((k) => own[k] !== typical[k]))
      .map(([keys, words]) => ({ label: words(own, typical), push: z - logit(m, { ...own, ...Object.fromEntries(keys.map((k) => [k, typical[k]])) }) }))
      .filter((f) => f.label && f.push > 0.05).sort((x, y) => y.push - x.push).slice(0, count).map((f) => f.label);
  }

  // The sponsor board ignores what a rescuer controls in the listing itself, so nobody can move a pet
  // up the board by posting fewer photos or a shorter description.
  function boardView(m, pet) {
    const typical = Object.fromEntries(m.facts.map((k, j) => [k, m.typical[j]]));
    return { ...pet, PhotoAmt: typical.PhotoAmt, DescriptionLength: typical.DescriptionLength };
  }

  // What is left after payment fees when `donors` people each give `amount`.
  function afterFees(donors, amount) {
    const fees = donors * (FEE.fixed + FEE.rate * amount);
    return { gross: donors * amount, fees, net: donors * amount - fees };
  }

  // Only things a shelter can change about the listing itself. Associations, not proven causes.
  function listingTips(m, pet) {
    const now = predict(m, pet);
    return [
      ['Add photos (5 or more)', { PhotoAmt: Math.max(Number(pet.PhotoAmt || 0), 5) }],
      ['Write a fuller description (600+ characters)', { DescriptionLength: Math.max(Number(pet.DescriptionLength || 0), 600) }],
    ].map(([text, change]) => ({ text, drop: now - predict(m, { ...pet, ...change }) }))
      .filter((t) => t.drop >= 0.01).sort((a, b) => b.drop - a.drop);
  }

  // state: { [petId]: { total, byDay: { 'YYYY-MM-DD': amount } } }. Returns a new state or an error.
  function pledge(state, petId, amount, day) {
    if (!AMOUNTS.includes(amount)) return { error: 'Choose one of the listed amounts.' };
    const old = state[petId] || { total: 0, byDay: {} };
    const today = old.byDay[day] || 0;
    if (today + amount > DAILY_CAP) return { error: `The test limit is ${CURRENCY}${DAILY_CAP} per pet per day.` };
    return { state: { ...state, [petId]: { total: old.total + amount, byDay: { ...old.byDay, [day]: today + amount } } } };
  }

  g.Score = { predict, reasons, listingTips, boardView, afterFees, pledge, AMOUNTS, DAILY_CAP, CURRENCY, FEE };
})(globalThis);
