import * as d3 from "d3";

export function parseData(input) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = (event) => {
      const text = String(event.target.result || "");
      // AddressTable and legacy slices contain large runs of empty comma rows.
      const compact = text
        .split(/\r?\n/)
        .filter((line) => !/^[\s,]*$/.test(line))
        .join("\n");
      resolve(d3.csvParse(compact));
    };
    reader.onerror = reject;
    reader.readAsText(input);
  });
}

export function cleanData(objArr) {
  const columns = objArr.columns;
  const cleanObjArr = [];
  for (const rowObj of objArr) {
    for (const header of columns) {
      if (checkEmpty(rowObj[header])) rowObj[header] = "NULL";
    }
    cleanObjArr.push(rowObj);
  }
  return { cleanObjArr, columns };
}

function checkEmpty(value) {
  const valueTrimmed = String(value ?? "").trim().toLowerCase();
  return (
    valueTrimmed.length === 0 ||
    valueTrimmed === "none" ||
    valueTrimmed === "null" ||
    valueTrimmed === "n/a"
  );
}
