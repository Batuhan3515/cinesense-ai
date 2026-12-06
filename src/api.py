from typing import Literal, Optional
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from src.search_engine import CineSenseEngine

app = FastAPI(
    title="CineSense AI API",
    description="Çok dilli anlam tabanlı ve hibrit film öneri motoru (IMDb + TMDB)",
    version="1.5.0",
)

motor = CineSenseEngine()


@app.get("/")
def ana_sayfa():
    return FileResponse("src/static/index.html")


@app.get("/ara")
def film_ara(
    sorgu: str = Query(..., description="Doğal dilde film arama cümlesi"),
    limit: int = Query(10, ge=1, le=20, description="Sayfa başına film sayısı"),
    offset: int = Query(0, ge=0, description="Atlanacak film sayısı (sayfalama)"),
    min_yil: Optional[int] = Query(None, description="Minimum çıkış yılı"),
    min_puan: Optional[float] = Query(None, ge=0.0, le=10.0, description="Minimum IMDb puanı"),
    min_oy: Optional[int] = Query(None, ge=0, description="Minimum oy sayısı"),
    dahil_tur: Optional[str] = Query(None, description="Dahil edilecek tür (örn: gerilim)"),
    haric_tur: Optional[str] = Query(None, description="Hariç tutulacak tür (örn: korku, aksiyon)"),
    sirala: Literal["akilli", "imdb", "eslesme"] = Query(
        "akilli", description="Sıralama modu: akilli, imdb veya eslesme"
    ),
):
    veri = motor.ara(
        sorgu=sorgu,
        limit=limit,
        offset=offset,
        min_yil=min_yil,
        min_puan=min_puan,
        min_oy=min_oy,
        dahil_tur=dahil_tur,
        haric_tur=haric_tur,
        sirala=sirala,
    )
    return {
        "sorgu": sorgu,
        "sirala": sirala,
        "offset": offset,
        "limit": limit,
        "adet": len(veri["sonuclar"]),
        "toplam_aday": veri["toplam_aday"],
        "daha_fazla_var": veri["daha_fazla_var"],
        "sonuclar": veri["sonuclar"],
    }


@app.get("/benzer")
def benzer_bul(
    film_adi: str = Query(..., description="Referans film adı (örn: The Prestige)"),
    limit: int = Query(10, ge=1, le=20, description="Sayfa başına film sayısı"),
    offset: int = Query(0, ge=0, description="Atlanacak film sayısı (sayfalama)"),
    min_yil: Optional[int] = Query(None, description="Minimum çıkış yılı"),
    min_puan: Optional[float] = Query(None, ge=0.0, le=10.0, description="Minimum IMDb puanı"),
    min_oy: Optional[int] = Query(None, ge=0, description="Minimum oy sayısı"),
    dahil_tur: Optional[str] = Query(None, description="Dahil edilecek tür (örn: gerilim)"),
    haric_tur: Optional[str] = Query(None, description="Hariç tutulacak tür (örn: korku, aksiyon)"),
    sirala: Literal["akilli", "imdb", "eslesme"] = Query(
        "akilli", description="Sıralama modu: akilli, imdb veya eslesme"
    ),
):
    baslik, veri = motor.benzer_filmler(
        film_adi=film_adi,
        limit=limit,
        offset=offset,
        sirala=sirala,
        min_yil=min_yil,
        min_puan=min_puan,
        min_oy=min_oy,
        dahil_tur=dahil_tur,
        haric_tur=haric_tur,
    )
    if not baslik:
        raise HTTPException(status_code=404, detail=f"'{film_adi}' veritabanında bulunamadı.")
    return {
        "referans_film": baslik,
        "sirala": sirala,
        "offset": offset,
        "limit": limit,
        "adet": len(veri["sonuclar"]),
        "toplam_aday": veri["toplam_aday"],
        "daha_fazla_var": veri["daha_fazla_var"],
        "sonuclar": veri["sonuclar"],
    }