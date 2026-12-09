const names = ["welcome.txt", "plan.txt"];
const [welcome, plan] = await Promise.all([
  tools.note_read({ name: "welcome.txt" }), tools.note_read({ name: "plan.txt" })
]);
console.log("Read " + names.join(" and "));
const content = ["Prompt: " + prompt.slice(0, 1000), welcome, plan].join("\n\n");
const bytes = await tools.note_write({ name: "summary.txt", content });
return { read: names, written: "summary.txt", bytes: Number(bytes) };
