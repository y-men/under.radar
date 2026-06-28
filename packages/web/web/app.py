import os
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pyfiglet import Figlet
from contextlib import asynccontextmanager
from dotenv import load_dotenv
import uvicorn

load_dotenv()

BASE_DIR = Path(__file__).parent
version = os.getenv('VERSION', '0.1.001')

# Print the ASCII art banner when service starts
# TODO: Eventually will need to move it to a logging lib since we always use this banner :)
def print_startup_banner() -> None:
    figlet = Figlet(font="small")
    banner = figlet.renderText("under radar")
    lines = banner.split("\n")
    if lines and not lines[-1]:
        lines.pop()
    for line in lines[:-2]:
        print(line)
    if lines:
        print(f"{lines[-2]} v.{version}")
        print(lines[-1])

@asynccontextmanager
async def startup_banner(app):
    print_startup_banner()
    yield

app = FastAPI(title="under.radar", version=version, lifespan=startup_banner)
app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")
templates = Jinja2Templates(directory=BASE_DIR / "templates")


# Mock data for demo domain
DEMO_STOCKS = [
    {
        "ticker": "INTC",
        "name": "Intel Corporation",
        "sector": "Semiconductors",
        "price": 22.45,
        "change_pct": -3.2,
        "rsi": 24.5,
        "description": "Semiconductor giant trading near 52-week lows amid foundry transition. "
                       "Market has priced in worst-case scenario while ignoring $20B CHIPS Act funding.",
        "justifications": [
            "RSI at 24.5 - deep oversold territory",
            "P/E ratio 40% below sector median",
            "Insider buying accelerated in past 30 days",
        ],
        "chart_data": [45.2, 42.1, 38.7, 35.3, 30.8, 28.1, 25.4, 23.9, 22.1, 22.45],
        "yahoo_url": "https://finance.yahoo.com/quote/INTC",
    },
    {
        "ticker": "NKE",
        "name": "Nike Inc",
        "sector": "Consumer Discretionary",
        "price": 71.30,
        "change_pct": -2.8,
        "rsi": 27.1,
        "description": "Athletic footwear leader oversold on inventory concerns. "
                       "Brand strength and direct-to-consumer shift remain intact long-term catalysts.",
        "justifications": [
            "RSI at 27.1 - firmly in oversold range",
            "Dividend yield at 5-year high",
            "Free cash flow remains strong despite revenue dip",
        ],
        "chart_data": [102.5, 97.3, 91.8, 88.2, 83.5, 79.1, 76.4, 74.2, 72.0, 71.3],
        "yahoo_url": "https://finance.yahoo.com/quote/NKE",
    },
    {
        "ticker": "PFE",
        "name": "Pfizer Inc",
        "sector": "Pharmaceuticals",
        "price": 26.80,
        "change_pct": -1.5,
        "rsi": 28.3,
        "description": "Pharma major beaten down post-COVID revenue cliff. "
                       "Pipeline of 19 potential blockbusters and oncology acquisitions undervalued.",
        "justifications": [
            "RSI at 28.3 - approaching oversold threshold",
            "Forward P/E near decade low at 10.2x",
            "6.1% dividend yield with 15-year growth streak",
        ],
        "chart_data": [38.5, 36.2, 33.8, 31.5, 30.1, 29.4, 28.7, 27.9, 27.2, 26.8],
        "yahoo_url": "https://finance.yahoo.com/quote/PFE",
    },
    {
        "ticker": "BABA",
        "name": "Alibaba Group",
        "sector": "E-Commerce",
        "price": 84.60,
        "change_pct": -4.1,
        "rsi": 22.8,
        "description": "Chinese e-commerce leader at steep discount to intrinsic value. "
                       "Cloud computing growth reaccelerating while regulatory headwinds ease.",
        "justifications": [
            "RSI at 22.8 - extreme oversold reading",
            "Trading at 8.5x forward earnings vs 25x historical average",
            "Share buyback program of $25B signals management confidence",
        ],
        "chart_data": [117.3, 112.8, 105.4, 99.1, 94.7, 91.2, 88.5, 86.3, 85.1, 84.6],
        "yahoo_url": "https://finance.yahoo.com/quote/BABA",
    },
]

@app.get("/api/demo", response_model=None)
def get_demo_stocks() -> dict:
    return {"domain": "demo", "stocks": DEMO_STOCKS}


@app.get("/", response_class=HTMLResponse)
def home(request: Request) -> HTMLResponse:
    return templates.TemplateResponse("home.html", {
        "request": request,
        "stocks": DEMO_STOCKS,
    })

def main():
    uvicorn.run("web.app:app", host="0.0.0.0", port=8080, reload=True)

if __name__ == "__main__":
    main()



