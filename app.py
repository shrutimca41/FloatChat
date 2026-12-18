from flask import Flask, jsonify, request, send_from_directory, Response
import os
import tempfile
import nlp
import argo_data

app = Flask(__name__, static_folder="static")
app.config["MAX_CONTENT_LENGTH"] = 80 * 1024 * 1024  # 80 MB uploads


def explain(param, p):
    st = p["stats"].get(param)
    if not st:
        return f"Float {p['float']} (cycle {p['cycle']}, {p['date']}) has too few good readings for this parameter."
    if param == "TEMP":
        return (f"Float {p['float']} (cycle {p['cycle']}, {p['date']}): the water is {st['surface']} °C near the top and cools to "
                f"{st['min']} °C at {st['min_depth']:.0f} m. It falls fastest around {st['steepest_depth']:.0f} m - that is the thermocline.")
    return (f"Float {p['float']} (cycle {p['cycle']}, {p['date']}): salinity is {st['surface']} PSU near the top; the lowest is "
            f"{st['min']} PSU at {st['min_depth']:.0f} m and the highest is {st['max']} PSU at {st['max_depth']:.0f} m.")


@app.route("/")
def home():
    return send_from_directory("static", "index.html")


@app.route("/api/upload", methods=["POST"])
def upload():
    f = request.files.get("file")
    if not f or not f.filename:
        return jsonify({"ok": False, "error": "Choose a file first."}), 400
    suffix = "." + f.filename.rsplit(".", 1)[-1]
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        f.save(tmp.name)
    try:
        info = argo_data.read_upload(tmp.name, f.filename)
        return jsonify({"ok": True, "info": info})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 400
    finally:
        os.remove(tmp.name)


@app.route("/api/upload/status")
def upload_status():
    return jsonify({"info": argo_data.UPLOAD_INFO})


@app.route("/api/upload/clear", methods=["POST"])
def upload_clear():
    argo_data.clear_upload()
    return jsonify({"ok": True})


@app.route("/sample.csv")
def sample_csv():
    return Response(argo_data.sample_csv(), mimetype="text/csv",
                    headers={"Content-Disposition": "attachment; filename=floatchat_sample_dataset.csv"})


@app.route("/api/chat", methods=["POST"])
def chat():
    body = request.get_json(force=True)
    q = (body.get("question") or "").strip()
    use_up = bool(body.get("use_upload")) and argo_data.UPLOADED is not None
    if not q:
        return jsonify({"kind": "error", "answer": "Type a question first."})
    parsed = nlp.parse(q)
    if parsed["kind"] == "faq":
        return jsonify(parsed)

    if use_up:  # answer from the uploaded file; only filter by what the user actually asked for
        parsed["notes"] = []
        if not parsed["region_given"] and not parsed["float_id"]:
            parsed["regions"], parsed["compare"] = [], False
        if not parsed["date_given"]:
            parsed["dates"], parsed["date_label"] = None, "all dates in your file"

    all_profiles, warnings, source, total = [], [], "", 0
    targets = parsed["regions"] or [{"name": None, "box": None}]
    for r in targets:
        if use_up:
            df, source, warn = argo_data.get_uploaded(r["box"], parsed["dates"], parsed["float_id"]), "your uploaded dataset", None
        else:
            df, source, warn = argo_data.get_data(r["box"], parsed["dates"], parsed["depth"], parsed["float_id"])
        if warn and warn not in warnings:
            warnings.append(warn)
        n, profs = argo_data.build(df, parsed["depth"], 25 if parsed["compare"] else 40)
        for p in profs:
            p["region"] = r["name"]
        total += n
        all_profiles += profs

    if not all_profiles:
        msg = "I understood your question but found no matching profiles."
        msg += " Try another region or year, or a wider depth window." if not use_up else " Your file may not cover that region, date or depth - try a broader question."
        return jsonify({"kind": "data", "parsed": parsed, "source": source, "warnings": warnings, "profiles": [], "answer": msg})
    text = explain(parsed["param"], all_profiles[0])
    if parsed["compare"]:
        for name in [r["name"] for r in parsed["regions"]]:
            ps = [p for p in all_profiles if p["region"] == name]
            vals = [p["stats"][parsed["param"]]["surface"] for p in ps if p["stats"].get(parsed["param"])]
            if vals:
                text += f" {name.title()}: average near-surface {parsed['param_label']} {sum(vals)/len(vals):.2f} over {len(vals)} profiles."
    return jsonify({"kind": "data", "parsed": parsed, "source": source, "warnings": warnings,
                    "total_profiles": total, "shown": len(all_profiles), "profiles": all_profiles, "answer": text})


if __name__ == "__main__":
    app.run(debug=True, port=5000)
