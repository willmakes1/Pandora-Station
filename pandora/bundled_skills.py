"""Reviewed starter sources; installation is explicit, never automatic at startup.

Authored by Codex following Harley's proposal. Tests establish only their stated
cases. Registry revisions remain user-editable and may differ from this source.
"""

JSON2CSV_CODE = r'''
// Codex-authored local utility proposed by Harley; no file or network access.
function run(context) {
    const input = context.input;
    const object = x => x !== null && typeof x === "object" && !Array.isArray(x);
    const own = (x, k) => Object.prototype.hasOwnProperty.call(x, k);
    if (!object(input) || Object.keys(input).some(k => k !== "records" && k !== "columns"))
        throw new Error("input requires records and optional columns only");
    const rows = input.records;
    if (!Array.isArray(rows) || rows.length < 1 || rows.length > 50 || rows.some(r => !object(r)))
        throw new Error("records requires 1 to 50 JSON objects");
    const scalar = v => v === null || typeof v === "string" || typeof v === "boolean" ||
        (typeof v === "number" && Number.isFinite(v));
    if (rows.some(r => Object.values(r).some(v => !scalar(v))))
        throw new Error("record values must be finite scalars or null; nested data is unsupported");
    const columns = own(input, "columns") ? input.columns : [...new Set(rows.flatMap(r => Object.keys(r)))];
    if (!Array.isArray(columns) || columns.length < 1 || columns.length > 20 ||
        columns.some(k => typeof k !== "string" || !k.length || k.length > 80) ||
        new Set(columns).size !== columns.length)
        throw new Error("columns requires 1 to 20 unique nonempty names, at most 80 characters each");
    function cell(value) {
        if (value === undefined || value === null) return "";
        let s = String(value);
        if (/[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]/.test(s))
            throw new Error("CSV cannot contain control characters other than tab/newline");
        // Keep spreadsheet software from evaluating strings as formulas.
        // Numeric negatives remain numeric; the apostrophe is intentional data.
        if (typeof value === "string" && (/^\s*[=+@-]/.test(s) || /^[\t\r\n]/.test(s))) s = "'" + s;
        return /[",\r\n]/.test(s) ? '"' + s.replace(/"/g, '""') + '"' : s;
    }
    const lines = [columns.map(cell).join(",")];
    for (const row of rows) lines.push(columns.map(k => cell(own(row, k) ? row[k] : null)).join(","));
    const text = lines.join("\r\n");
    if (text.length > 4000) throw new Error("CSV exceeds 4000 characters; split the dataset");
    return {text: text};
}
'''.strip()


def json2csv_definition():
    return {'id': 'json2csv', 'name': 'JSON to CSV', 'expected_revision': 0,
            'description': 'Codex-authored local converter proposed by Harley. run_skill input: records (1–50 objects with scalar/null values), optional columns (1–20 unique strings). Returns CSV text, not a saved file. Missing/null values become empty cells. Default columns follow first appearance; explicit columns select/order fields. Quotes, commas and line breaks are escaped; formula-like strings receive an apostrophe for spreadsheet use. Input max 3000 UTF-8 bytes; output max 4000 characters. Does not infer sentiment or collect data. Test before trusting a modified revision.',
            'code': JSON2CSV_CODE}


def json2csv_test_cases():
    return [
        {'context': {'input': {'records': [{'name': 'User', 'count': 2}, {'name': 'Harley', 'count': 3}]}},
         'expected': {'text': 'name,count\r\nUser,2\r\nHarley,3'}},
        {'context': {'input': {'records': [{'note': 'Hello, "User"\nagain', 'ready': True, 'empty': None}],
                              'columns': ['note', 'ready', 'empty']}},
         'expected': {'text': 'note,ready,empty\r\n"Hello, ""User""\nagain",true,'}},
        {'context': {'input': {'records': [{'name': '=1+2', 'value': -3}, {'name': 'Zoë'}]}},
         'expected': {'text': "name,value\r\n'=1+2,-3\r\nZoë,"}},
    ]
