import difflib
import math
import re
import chromadb
from sentence_transformers import SentenceTransformer


class CineSenseEngine:
    TUR_CEVIRI = {
        "aksiyon": "action",
        "macera": "adventure",
        "animasyon": "animation",
        "komedi": "comedy",
        "suc": "crime",
        "belgesel": "documentary",
        "dram": "drama",
        "drama": "drama",
        "aile": "family",
        "fantastik": "fantasy",
        "fantezi": "fantasy",
        "fantazi": "fantasy",
        "yabanci": "foreign",
        "tarih": "history",
        "korku": "horror",
        "muzik": "music",
        "gizem": "mystery",
        "romantik": "romance",
        "ask": "romance",
        "bilim kurgu": "science fiction",
        "bilimkurgu": "science fiction",
        "bilim-kurgu": "science fiction",
        "scifi": "science fiction",
        "gerilim": "thriller",
        "savas": "war",
        "western": "western",
        "tv filmi": "tv movie",
    }

    KULT_KELIMELER = {
        "kult",
        "efsane",
        "efsanevi",
        "basyapit",
        "klasik",
        "en iyi",
        "masterpiece",
        "iconic",
    }

    def __init__(self, db_path="chroma_db"):
        print("Motor başlatılıyor (model ve veritabanı yükleniyor)...")
        self.model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
        self.client = chromadb.PersistentClient(path=db_path)
        self.koleksiyon = self.client.get_collection(name="movies")
        self.toplam_film = self.koleksiyon.count()
        self._tur_havuzu = sorted(
            set(self.TUR_CEVIRI.keys()) | set(self.TUR_CEVIRI.values()),
            key=len,
            reverse=True,
        )

    def _normallestir(self, metin):
        cevir = str.maketrans("ÇĞİIÖŞÜçğıöşü", "cgiiosucgiosu")
        return metin.translate(cevir).lower()

    def _turleri_coz(self, tur_metni):
        """Türkçe veya İngilizce tür girdilerini yazım hatalarını tolere ederek TMDB türlerine çevirir."""
        if not tur_metni:
            return []
        parcalar = [self._normallestir(p).strip() for p in str(tur_metni).split(",")]
        cozulenler = []

        for parca in parcalar:
            if not parca:
                continue
            if parca in self.TUR_CEVIRI:
                cozulenler.append(self.TUR_CEVIRI[parca])
            elif parca in self.TUR_CEVIRI.values():
                cozulenler.append(parca)
            else:
                eslesme = difflib.get_close_matches(
                    parca, self._tur_havuzu, n=1, cutoff=0.72
                )
                if eslesme:
                    yakalanan = eslesme[0]
                    cozulenler.append(self.TUR_CEVIRI.get(yakalanan, yakalanan))
                else:
                    cozulenler.append(parca)

        return list(dict.fromkeys(cozulenler))

    def _sorgu_analiz(self, sorgu):
        """Sorgudan tür niyetini, olumsuz türleri ve kült/kalite vurgusunu çıkarır."""
        norm = self._normallestir(sorgu)
        istenen_turler = []
        haric_turler = []

        for kelime in self._tur_havuzu:
            eslesme = re.search(rf"\b{re.escape(kelime)}\b", norm)
            if not eslesme:
                continue

            sonrasi = norm[eslesme.end() : eslesme.end() + 25]
            olumsuz = bool(
                re.match(r"^\s+(olmayan|olmasin|haric|istemiyorum|degil)\b", sonrasi)
            )
            hedef_tur = self.TUR_CEVIRI.get(kelime, kelime)

            if olumsuz:
                haric_turler.append(hedef_tur)
            else:
                istenen_turler.append(hedef_tur)

        istenen_turler = list(dict.fromkeys(istenen_turler))
        haric_turler = list(dict.fromkeys(haric_turler))
        istenen_turler = [t for t in istenen_turler if t not in haric_turler]

        kult_modu = any(
            re.search(rf"\b{re.escape(k)}\b", norm) for k in self.KULT_KELIMELER
        )

        # 'kült' kelimesinin vektör aramasında tarikat (cult) anlamını tetiklemesini önle
        temiz_sorgu = re.sub(r"\bk[uü]lt\b", "", sorgu, flags=re.IGNORECASE).strip()
        if istenen_turler:
            temiz_sorgu = f"{temiz_sorgu}. Genres: {', '.join(istenen_turler)}"

        return {
            "vektor_sorgu": temiz_sorgu or sorgu,
            "istenen_turler": istenen_turler,
            "haric_turler": haric_turler,
            "kult_modu": kult_modu,
        }

    def _birlesik_skor(
        self, benzerlik, puan, oy_sayisi, imdb_var=True, tur_uyumu=0.0, kult_modu=False
    ):
        """Anlam, puan, oy güvenilirliği ve tür uyumunu tek skorda birleştirir."""
        puan_norm = max(0.0, min(puan / 10.0, 1.0))
        olcek = 6.0 if imdb_var else 4.0
        oy_guveni = min(math.log10(oy_sayisi + 1) / olcek, 1.0)

        if kult_modu:
            temel = (0.40 * benzerlik) + (0.35 * puan_norm) + (0.25 * oy_guveni)
            bonus = 0.25 * tur_uyumu
        else:
            temel = (0.70 * benzerlik) + (0.20 * puan_norm) + (0.10 * oy_guveni)
            bonus = 0.20 * tur_uyumu

        return round(temel + bonus, 4)

    def _film_objesi(self, meta, mesafe, istenen_turler=None, kult_modu=False):
        benzerlik = round(1 - mesafe, 4)
        tmdb_puan = float(meta.get("vote_average", 0.0))
        tmdb_oy = int(meta.get("vote_count", 0))
        imdb_puan = float(meta.get("imdb_rating", 0.0))
        imdb_oy = int(meta.get("imdb_votes", 0))

        imdb_var = imdb_puan > 0
        aktif_puan = imdb_puan if imdb_var else tmdb_puan
        aktif_oy = imdb_oy if imdb_var else tmdb_oy

        film_turleri = meta["genres"].lower()
        tur_uyumu = 0.0
        if istenen_turler:
            eslesen = sum(1 for t in istenen_turler if t in film_turleri)
            tur_uyumu = eslesen / len(istenen_turler)

        skor = self._birlesik_skor(
            benzerlik,
            aktif_puan,
            aktif_oy,
            imdb_var=imdb_var,
            tur_uyumu=tur_uyumu,
            kult_modu=kult_modu,
        )

        return {
            "title": meta["title"],
            "year": meta["year"],
            "imdb_rating": imdb_puan if imdb_var else None,
            "imdb_votes": imdb_oy,
            "tmdb_rating": tmdb_puan,
            "tmdb_votes": tmdb_oy,
            "genres": meta["genres"],
            "director": meta["director"],
            "similarity": benzerlik,
            "score": skor,
            "overview": meta["overview"],
        }

    def _imdb_filtresini_geciyor_mu(self, film_obj, min_puan):
        if min_puan is None:
            return True
        imdb_degeri = film_obj.get("imdb_rating")
        if imdb_degeri is None:
            return False
        try:
            puan_float = float(imdb_degeri)
        except (TypeError, ValueError):
            return False
        if math.isnan(puan_float) or puan_float <= 0:
            return False
        return puan_float >= float(min_puan)

    def _oy_filtresini_geciyor_mu(self, film_obj, min_oy):
        if min_oy is None:
            return True
        try:
            hedef_oy = int(min_oy)
        except (TypeError, ValueError):
            return True
        if hedef_oy <= 0:
            return True

        imdb_oy = int(film_obj.get("imdb_votes") or 0)
        tmdb_oy = int(film_obj.get("tmdb_votes") or 0)
        aktif_oy = imdb_oy if imdb_oy > 0 else tmdb_oy
        return aktif_oy >= hedef_oy

    def _sirala(self, adaylar, sirala):
        if sirala == "eslesme":
            adaylar.sort(key=lambda x: (x["similarity"], x["score"]), reverse=True)
            return adaylar

        adaylar.sort(key=lambda x: x["score"], reverse=True)
        if sirala == "imdb":
            guclu_adaylar = adaylar[:50]
            guclu_adaylar.sort(
                key=lambda x: (
                    x["imdb_rating"] if x["imdb_rating"] is not None else -1.0,
                    x["score"],
                ),
                reverse=True,
            )
            return guclu_adaylar
        return adaylar

    def _where_olustur(self, min_yil=None):
        if min_yil is not None:
            return {"year": {"$gte": min_yil}}
        return None

    def ara(
        self,
        sorgu,
        limit=10,
        offset=0,
        min_yil=None,
        min_puan=None,
        min_oy=None,
        dahil_tur=None,
        haric_tur=None,
        sirala="akilli",
    ):
        analiz = self._sorgu_analiz(sorgu)
        secili_dahil_turler = [
            t for t in self._turleri_coz(dahil_tur) if t not in analiz["haric_turler"]
        ]
        haric_liste = list(
            dict.fromkeys(
                [t for t in self._turleri_coz(haric_tur) if t not in secili_dahil_turler]
                + analiz["haric_turler"]
            )
        )
        istenen_turler = [
            t
            for t in dict.fromkeys(secili_dahil_turler + analiz["istenen_turler"])
            if t not in haric_liste
        ]
        kult_modu = analiz["kult_modu"]

        vektor_metni = analiz["vektor_sorgu"]
        if secili_dahil_turler and not analiz["istenen_turler"]:
            vektor_metni = f"{vektor_metni}. Genres: {', '.join(secili_dahil_turler)}"

        sorgu_vektoru = self.model.encode(vektor_metni).tolist()
        where_filtre = self._where_olustur(min_yil)

        havuz_boyutu = min(250, self.toplam_film)
        ham_sonuc = self.koleksiyon.query(
            query_embeddings=[sorgu_vektoru],
            n_results=havuz_boyutu,
            where=where_filtre,
        )

        adaylar = []
        gorulen_idler = set()

        for film_id, meta, mesafe in zip(
            ham_sonuc["ids"][0],
            ham_sonuc["metadatas"][0],
            ham_sonuc["distances"][0],
        ):
            film_turleri = meta["genres"].lower()
            if any(tur in film_turleri for tur in haric_liste):
                continue
            if secili_dahil_turler and not all(
                tur in film_turleri for tur in secili_dahil_turler
            ):
                continue

            film_obj = self._film_objesi(
                meta,
                mesafe,
                istenen_turler=istenen_turler,
                kult_modu=kult_modu,
            )
            if not self._imdb_filtresini_geciyor_mu(film_obj, min_puan):
                continue
            if not self._oy_filtresini_geciyor_mu(film_obj, min_oy):
                continue

            gorulen_idler.add(film_id)
            adaylar.append(film_obj)

        # Güvenlik ağı: İstenen/dahil türlere uyan filmleri geniş havuzda da yakala
        if istenen_turler:
            taban_benzerlik = min((a["similarity"] for a in adaylar), default=0.35)
            taban_mesafe = round(1.0 - taban_benzerlik, 4)
            tum_kayitlar = self.koleksiyon.get(where=where_filtre, include=["metadatas"])

            for film_id, meta in zip(tum_kayitlar["ids"], tum_kayitlar["metadatas"]):
                if film_id in gorulen_idler:
                    continue
                film_turleri = meta["genres"].lower()
                if any(tur in film_turleri for tur in haric_liste):
                    continue
                if secili_dahil_turler and not all(
                    tur in film_turleri for tur in secili_dahil_turler
                ):
                    continue
                if all(tur in film_turleri for tur in istenen_turler):
                    film_obj = self._film_objesi(
                        meta,
                        taban_mesafe,
                        istenen_turler=istenen_turler,
                        kult_modu=kult_modu,
                    )
                    if not self._imdb_filtresini_geciyor_mu(film_obj, min_puan):
                        continue
                    if not self._oy_filtresini_geciyor_mu(film_obj, min_oy):
                        continue

                    gorulen_idler.add(film_id)
                    adaylar.append(film_obj)

        adaylar = self._sirala(adaylar, sirala)
        sayfa = adaylar[offset : offset + limit]

        return {
            "sonuclar": sayfa,
            "toplam_aday": len(adaylar),
            "daha_fazla_var": (offset + limit) < len(adaylar),
        }

    def benzer_filmler(
        self,
        film_adi,
        limit=10,
        offset=0,
        sirala="akilli",
        min_yil=None,
        min_puan=None,
        min_oy=None,
        dahil_tur=None,
        haric_tur=None,
    ):
        tum_kayitlar = self.koleksiyon.get(include=["metadatas"])
        baslik_haritasi = {}

        for film_id, meta in zip(tum_kayitlar["ids"], tum_kayitlar["metadatas"]):
            anahtar = meta["title"].lower()
            if anahtar not in baslik_haritasi:
                baslik_haritasi[anahtar] = (film_id, meta["title"])

        aranan = film_adi.lower().strip()
        hedef_id = None
        hedef_baslik = None

        if aranan in baslik_haritasi:
            hedef_id, hedef_baslik = baslik_haritasi[aranan]
        else:
            eslesme = difflib.get_close_matches(
                aranan, baslik_haritasi.keys(), n=1, cutoff=0.72
            )
            if eslesme:
                hedef_id, hedef_baslik = baslik_haritasi[eslesme[0]]

        if not hedef_id:
            return None, None

        hedef_veri = self.koleksiyon.get(ids=[hedef_id], include=["embeddings"])
        hedef_vektor = [float(x) for x in hedef_veri["embeddings"][0]]

        secili_dahil_turler = self._turleri_coz(dahil_tur)
        haric_liste = [
            t for t in self._turleri_coz(haric_tur) if t not in secili_dahil_turler
        ]

        havuz_boyutu = min(250, self.toplam_film)
        ham_sonuc = self.koleksiyon.query(
            query_embeddings=[hedef_vektor],
            n_results=havuz_boyutu,
        )

        adaylar = []
        for film_id, meta, mesafe in zip(
            ham_sonuc["ids"][0],
            ham_sonuc["metadatas"][0],
            ham_sonuc["distances"][0],
        ):
            if film_id == hedef_id:
                continue

            film_turleri = meta.get("genres", "").lower()
            if any(tur in film_turleri for tur in haric_liste):
                continue
            if secili_dahil_turler and not all(
                tur in film_turleri for tur in secili_dahil_turler
            ):
                continue

            if min_yil is not None:
                try:
                    if int(str(meta.get("year", ""))[:4]) < int(min_yil):
                        continue
                except (TypeError, ValueError):
                    continue

            film_obj = self._film_objesi(meta, mesafe)
            if not self._imdb_filtresini_geciyor_mu(film_obj, min_puan):
                continue
            if not self._oy_filtresini_geciyor_mu(film_obj, min_oy):
                continue

            adaylar.append(film_obj)

        adaylar = self._sirala(adaylar, sirala)
        sayfa = adaylar[offset : offset + limit]

        return hedef_baslik, {
            "sonuclar": sayfa,
            "toplam_aday": len(adaylar),
            "daha_fazla_var": (offset + limit) < len(adaylar),
        }