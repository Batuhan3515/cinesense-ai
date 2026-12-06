import json
import pandas as pd


def isimleri_cikar(json_metin, limit=None):
    """JSON listesindeki 'name' alanlarını virgülle ayrılmış metne çevirir."""
    if not isinstance(json_metin, str):
        return ""
    try:
        ogeler = json.loads(json_metin)
        isimler = [oge["name"] for oge in ogeler if "name" in oge]
        if limit:
            isimler = isimler[:limit]
        return ", ".join(isimler)
    except (json.JSONDecodeError, TypeError):
        return ""


def yonetmeni_bul(crew_metin):
    """Ekip (crew) listesinden sadece yönetmeni (Director) ayıklar."""
    if not isinstance(crew_metin, str):
        return ""
    try:
        ekip = json.loads(crew_metin)
        for kisi in ekip:
            if kisi.get("job") == "Director":
                return kisi.get("name", "")
    except (json.JSONDecodeError, TypeError):
        pass
    return ""


def veri_hazirla():
    # 1. Ham CSV dosyalarını oku
    movies = pd.read_csv("data/tmdb_5000_movies.csv")
    credits = pd.read_csv("data/tmdb_5000_credits.csv")
    print(f"Ham veri sayısı: {len(movies)} film")

    # 2. İki tabloyu film ID'si üzerinden birleştir
    df = movies.merge(
        credits[["movie_id", "cast", "crew"]],
        left_on="id",
        right_on="movie_id",
    )

    # 3. Özeti veya tarihi eksik olanları ve çok az oylu gürültü filmleri ele
    df = df.dropna(subset=["title", "overview", "release_date"]).copy()
    df = df[df["overview"].str.strip() != ""]
    df = df[df["vote_count"] >= 20]

    # 4. Karmaşık JSON sütunlarını okunabilir metne dönüştür
    df["genres_text"] = df["genres"].apply(isimleri_cikar)
    df["keywords_text"] = df["keywords"].apply(lambda x: isimleri_cikar(x, limit=10))
    df["cast_text"] = df["cast"].apply(lambda x: isimleri_cikar(x, limit=5))
    df["director"] = df["crew"].apply(yonetmeni_bul)
    df["year"] = pd.to_numeric(df["release_date"].str[:4], errors="coerce").fillna(0).astype(int)

    # 5. Yapay zeka modeli için zenginleştirilmiş anlam metni oluştur
    df["semantic_text"] = (
        "Title: " + df["title"]
        + ". Genres: " + df["genres_text"]
        + ". Director: " + df["director"]
        + ". Cast: " + df["cast_text"]
        + ". Keywords: " + df["keywords_text"]
        + ". Overview: " + df["overview"]
    )

    # 6. Yalnızca temiz ve gerekli sütunları yeni CSV olarak kaydet
    temiz_sutunlar = [
        "id", "title", "year", "vote_average", "vote_count",
        "genres_text", "director", "cast_text", "overview", "semantic_text",
    ]
    temiz_df = df[temiz_sutunlar].reset_index(drop=True)
    temiz_df.to_csv("data/clean_movies.csv", index=False)

    print(f"Temizlenmiş veri sayısı: {len(temiz_df)} film")
    print("Kaydedildi: data/clean_movies.csv\n")
    print("Örnek 1 film profili:")
    print(temiz_df.iloc[0]["semantic_text"])
if __name__ == "__main__":
    veri_hazirla()