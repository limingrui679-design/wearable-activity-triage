module.exports = async ({ click, choose, dl, A, view, a, rec }) => {
  await click("budget", 0);
  A(await a("acquire").isDisabled());
  await click("budget", 3);
  for (let i = 0; i < 3; i++) {
    await click("focus", i);
    await click("acquire");
    A(await a("acquire").isDisabled());
  }
  let x = (await dl()).results;
  A(x.rows[0].gyro);
  A.equal(x.rows[3].gyro, null);
  A.equal(x.rows[0].truth, null);
  await click("score");
  x = (await dl()).results;
  A.deepEqual(
    [x.manual.correct, x.learned.correct, x.margin.correct, x.baseline.correct],
    [10, 9, 7, 8],
  );
  await view("scored");
  await click("_tab", "study");
  x = (await dl()).results;
  A.deepEqual([x.calls, x.learned.correct, x.margin.correct], [646, 2636, 2637]);
  await click("rule", "margin");
  await click("_tab", "transfer");
  x = (await dl()).results;
  A.deepEqual([x.focus.n, x.focus.invariant], [2367, 0]);
  await click("cohort", "UCI");
  await choose("activity", 0);
  rec.benchmark = [646, 2636, 2637, 2367];
};
