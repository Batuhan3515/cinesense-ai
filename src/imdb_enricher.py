import csv
import os
import re
import urllib.request
import pandas as pd

IMDB_RATINGS_URL = "https://datasets.imdbws.com/title.ratings.tsv.gz"
IMDB_BASICS_URL = "https://datasets.imdbws.com/title.basics.tsv.gz"

RATINGS_PATH = "data/title.ratings.tsv.gz"
BASICS_PATH = "data/title.basics.tsv.gz"


def metin_normallestir(metin):
    """Başlık eşleştirmesi için metni küçük harfe çevirir ve noktalama işaretlerini siler."""
    if not isinstance(metin, str):
        return ""
    return re.sub(r"[^a-z0-9]", "", metin.lower())


def dosya_indir(url, hedef_yol):
    if os.path.exists(hedef_yol):
        print(f"Zaten mevcut, indirme atlanıyor: {hedef_yol}")
        return
    print(f"İndiriliyor: {url} ...")
    istek = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(istek) as yanit, open(hedef_yol, "wb") as dosya:
        while True:
            parca = yanit.read(1024 * 1024)
            if not parca:
                break
            dosya.write(parca)
    print(f"Kaydedildi: {hedef_yol}")


def imdb_eslestir():
    # 1. Resmi IMDb dosyalarını indir (ilk seferde ~200 MB, sonra tekrar indirmez)
    dosya_indir(IMDB_RATINGS_URL, RATINGS_PATH)
    dosya_indir(IMDB_BASICS_URL, BASICS_PATH)

    # 2. Mevcut temizlenmiş TMDB verisini oku
    df = pd.read_csv("data/clean_movies.csv")
    hedef_basliklar = set(df["title"].apply(metin_normallestir))
    print(f"TMDB film sayısı: {len(df)}")

    # 3. IMDb puanlarını hızlı erişim için sözlüğe al
    print("IMDb puan tablosu okunuyor...")
    ratings_df = pd.read_csv(RATINGS_PATH, sep="\t")
    puan_sozlugu = dict(
        zip(
            ratings_df["tconst"],
            zip(ratings_df["averageRating"], ratings_df["numVotes"]),
        )
    )

    # 4. Büyük IMDb kataloğunu RAM'i şişirmeden parça parça (chunk) tara
    print("IMDb kataloğu taranıyor (30-60 saniye sürebilir)...")
    imdb_harita = {}

    okuyucu = pd.read_csv(
        BASICS_PATH,
        sep="\t",
        usecols=["tconst", "titleType", "primaryTitle", "originalTitle", "startYear"],
        dtype=str,
        quoting=csv.QUOTE_NONE,
        chunksize=250_000,
        low_memory=False,
    )

    for parca in okuyucu:
        parca = parca[parca["titleType"] == "movie"]
        parca = parca[parca["tconst"].isin(puan_sozlugu)]
        parca = parca[parca["startYear"].fillna("").str.isdigit()].copy()

        if parca.empty:
            continue

        parca["norm_primary"] = parca["primaryTitle"].apply(metin_normallestir)
        parca["norm_original"] = parca["originalTitle"].apply(metin_normallestir)

        ilgili = parca[
            parca["norm_primary"].isin(hedef_basliklar)
            | parca["norm_original"].isin(hedef_basliklar)
        ]

        for satir in ilgili.itertuples(index=False):
            puan, oy = puan_sozlugu[satir.tconst]
            yil = int(satir.startYear)

            for norm_ad in (satir.norm_primary, satir.norm_original):
                if norm_ad not in hedef_basliklar:
                    continue
                anahtar = (norm_ad, yil)
                # Aynı isim ve yılda birden fazla kayıt varsa en çok oy alanı tut
                if anahtar not in imdb_harita or oy > imdb_harita[anahtar][1]:
                    imdb_harita[anahtar] = (float(puan), int(oy))

    # 5. TMDB filmlerini IMDb puanlarıyla eşleştir (±1 yıl festival/vizyon toleranslı)
    imdb_puanlari = []
    imdb_oylari = []
    eslesen = 0

    for satir in df.itertuples(index=False):
        norm_ad = metin_normallestir(satir.title)
        yil = int(satir.year)

        bulunan = (
            imdb_harita.get((norm_ad, yil))
            or imdb_harita.get((norm_ad, yil - 1))
            or imdb_harita.get((norm_ad, yil + 1))
        )

        if bulunan:
            imdb_puanlari.append(bulunan[0])
            imdb_oylari.append(bulunan[1])
            eslesen += 1
        else:
            imdb_puanlari.append(0.0)
            imdb_oylari.append(0)

    df["imdb_rating"] = imdb_puanlari
    df["imdb_votes"] = imdb_oylari
    df.to_csv("data/clean_movies.csv", index=False)

    print(
        f"\nTamamlandı! {len(df)} filmden {eslesen} tanesi IMDb ile eşleşti "
        f"(%{eslesen / len(df) * 100:.1f})."
    )
    ornek = df[df["title"] == "Batman Begins"]
    if not ornek.empty:
        s = ornek.iloc[0]
        print(
            f"Doğrulama -> {s['title']} ({s['year']}): "
            f"TMDB {s['vote_average']} | IMDb {s['imdb_rating']} ({s['imdb_votes']} oy)"
        )


if __name__ == "__main__":
    imdb_eslestir()