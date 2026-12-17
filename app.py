import os, math, requests
from flask import Flask, render_template, request, jsonify

app = Flask(__name__)
API_TOKEN = os.getenv("FOOTBALL_DATA_TOKEN", "").strip()
API_BASE = "https://api.football-data.org/v4"

# Demo data is clearly labeled; it is not a real fixture or betting recommendation.
DEMO_MATCHES = [
    {"id":"demo1","competition":"Demo League","home":"Garuda FC","away":"Rajawali United","date":"Contoh simulasi","home_xg":1.65,"away_xg":1.05,"source":"SIMULASI"},
    {"id":"demo2","competition":"Demo League","home":"Samudra FC","away":"Bintang Kota","date":"Contoh simulasi","home_xg":1.20,"away_xg":1.35,"source":"SIMULASI"},
]

def api_get(path, params=None):
    if not API_TOKEN:
        raise RuntimeError("Token API belum dipasang")
    r = requests.get(API_BASE + path, headers={"X-Auth-Token": API_TOKEN},
                     params=params or {}, timeout=15)
    r.raise_for_status()
    return r.json()

def poisson_pmf(k, lam):
    if lam <= 0:
        return 1.0 if k == 0 else 0.0
    return math.exp(-lam) * (lam ** k) / math.factorial(k)

def predict(home_xg, away_xg, max_goals=10):
    # Independent Poisson approximation. xG values here are inputs/estimates, not
    # automatically supplied by football-data.org.
    home_xg = max(0.05, min(float(home_xg), 5.0))
    away_xg = max(0.05, min(float(away_xg), 5.0))
    hp = [poisson_pmf(i, home_xg) for i in range(max_goals + 1)]
    ap = [poisson_pmf(i, away_xg) for i in range(max_goals + 1)]
    matrix = [[hp[h] * ap[a] for a in range(max_goals + 1)] for h in range(max_goals + 1)]
    # Renormalize truncated distribution
    total = sum(sum(row) for row in matrix)
    matrix = [[v / total for v in row] for row in matrix]
    home = sum(matrix[h][a] for h in range(max_goals+1) for a in range(max_goals+1) if h>a)
    draw = sum(matrix[h][a] for h in range(max_goals+1) for a in range(max_goals+1) if h==a)
    away = max(0.0, 1-home-draw)
    over25 = sum(matrix[h][a] for h in range(max_goals+1) for a in range(max_goals+1) if h+a>=3)
    btts = sum(matrix[h][a] for h in range(1,max_goals+1) for a in range(1,max_goals+1))
    dc = {"1X": home+draw, "X2": draw+away, "12": home+away}
    scores = sorted(
        [(h,a,matrix[h][a]) for h in range(max_goals+1) for a in range(max_goals+1)],
        key=lambda x:x[2], reverse=True
    )[:5]
    return {
        "home_xg": round(home_xg,2), "away_xg": round(away_xg,2),
        "home_win": home, "draw": draw, "away_win": away,
        "over25": over25, "under25": 1-over25, "btts_yes": btts, "btts_no": 1-btts,
        "double_chance": dc,
        "asian_home_minus_05": home,
        "scores": [{"score":f"{h}-{a}", "p":p} for h,a,p in scores]
    }

def get_matches():
    if API_TOKEN:
        try:
            data = api_get("/matches", {"status":"SCHEDULED"})
            matches=[]
            for m in data.get("matches", [])[:30]:
                matches.append({
                    "id": str(m.get("id")),
                    "competition": (m.get("competition") or {}).get("name","Kompetisi"),
                    "home": (m.get("homeTeam") or {}).get("name","Tuan rumah"),
                    "away": (m.get("awayTeam") or {}).get("name","Tim tandang"),
                    "date": (m.get("utcDate") or "")[:16].replace("T"," "),
                    "home_xg": 1.35, "away_xg": 1.10,
                    "source":"API FIXTURE; xG masih estimasi demo"
                })
            if matches:
                return matches, "Fixture diambil dari API; angka xG belum data aktual."
        except Exception as e:
            return DEMO_MATCHES, "API gagal atau batas akses tercapai; menampilkan simulasi. Detail: " + str(e)[:160]
    return DEMO_MATCHES, "Mode simulasi. Pasang FOOTBALL_DATA_TOKEN untuk mengambil jadwal dari API."

@app.route("/")
def index():
    matches, notice = get_matches()
    return render_template("index.html", matches=matches, notice=notice, api_connected=bool(API_TOKEN))

@app.route("/api/predict", methods=["POST"])
def api_predict():
    body = request.get_json(silent=True) or {}
    try:
        hx = float(body.get("home_xg", 1.4))
        ax = float(body.get("away_xg", 1.1))
        result = predict(hx, ax)
        odds = body.get("odds") or {}
        result["value_bets"] = {}
        for key, p in [("home_win",result["home_win"]),("draw",result["draw"]),("away_win",result["away_win"]),
                       ("over25",result["over25"]),("under25",result["under25"]),
                       ("btts_yes",result["btts_yes"]),("btts_no",result["btts_no"])]:
            try:
                odd = float(odds.get(key, 0))
                if odd > 1:
                    result["value_bets"][key] = {
                        "odds": odd, "implied_probability": 1/odd,
                        "edge": p - 1/odd, "expected_value_per_unit": p*odd-1
                    }
            except (ValueError, TypeError):
                pass
        return jsonify(result)
    except (ValueError, TypeError) as e:
        return jsonify({"error":"Masukkan angka xG yang valid."}), 400

@app.route("/health")
def health():
    return jsonify({"ok":True,"api_token_configured":bool(API_TOKEN)})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", "5000")))
