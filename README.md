# Sales Forecast API

Flask tabanlı makine öğrenmesi API'si - haftalık ve aylık satış tahminleme.

## Kurulum

1. Bağımlılıkları yükleyin:
```bash
pip install -r requirements.txt
```

2. `.env` dosyasını oluşturun:
```bash
cp .env.example .env
```

3. `.env` dosyasındaki `VALID_API_TOKENS` değerini kendi tokenlarınızla değiştirin:
```
VALID_API_TOKENS=sk_live_your_secret_token,sk_test_another_token
```

## Çalıştırma

```bash
PYTHONPATH=. python -m app.main
```

API `http://localhost:8000` adresinde çalışacaktır.

## Kullanım

### Endpoint
`POST /api/v1/predict`

### Headers
```
Authorization: Bearer sk_live_your_secret_token
Content-Type: application/json
```

### Örnek İstek
```json
{
  "data": [
    {"tarih": "2025-01-01", "satis": 100, "promosyon": 1},
    {"tarih": "2025-01-02", "satis": 120, "promosyon": 0}
  ],
  "prediction_period": 4,
  "prediction_frequency": "weekly",
  "model": "prophet",
  "feature_columns": ["promosyon"],
  "confidence_interval": true,
  "response_schema": "pdf_compatible"
}
```

### Desteklenen Modeller
- `prophet` (varsayılan)
- `xgboost`
- `lstm`

### Hata Kodları
- `400`: Geçersiz istek formatı
- `401`: Geçersiz/eksik authentication token
- `422`: Yetersiz veri (haftalık: min 12 hafta, aylık: min 6 ay)
- `500`: Model hatası
