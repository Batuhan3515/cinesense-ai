from sentence_transformers import SentenceTransformer, util

# 1. Türkçe ve İngilizce anlayabilen yapay zeka modelini yükle
print("Model yükleniyor...")
model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")

# 2. Test için 4 örnek film özeti
filmler = [
    "İki sihirbazın takıntıya dönüşen rekabeti, zekice kurgulanmış ters köşeler ve ağır bedeller.",
    "Masum bir öğretmenin küçük bir kasabada haksız bir suçlamayla dışlanması ve psikolojik çöküşü.",
    "Sınır bölgesinde kartellere karşı ahlaki çizgilerin bulanıklaştığı gergin ve gerçekçi operasyon.",
    "Uzayda geçen bol patlamalı, aksiyon odaklı ve süper kahramanların dünyayı kurtardığı macera."
]

# 3. Kullanıcının doğal dildeki arama sorgusu
sorgu = "karakter psikolojisi güçlü, gereksiz aksiyon olmayan gergin dram"

# 4. Metinleri sayısal anlam vektörlerine (embedding) çevir
film_vektorleri = model.encode(filmler, convert_to_tensor=True)
sorgu_vektoru = model.encode(sorgu, convert_to_tensor=True)

# 5. Kosinüs benzerliği ile sorguya en yakın filmleri hesapla
skorlar = util.cos_sim(sorgu_vektoru, film_vektorleri)[0]

# 6. Sonuçları yüksekten düşüğe sıralayıp ekrana yazdır
print(f"\nArama: '{sorgu}'\n")
for skor, film in sorted(zip(skorlar, filmler), reverse=True):
    print(f"Benzerlik: {skor:.4f} | {film}")