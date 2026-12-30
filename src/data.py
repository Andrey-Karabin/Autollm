"""Данные учебного эксперимента."""

CASES = [
    {
        "id": "R01",
        "text": "Доставили на день раньше обещанного. Очень доволен скоростью!",
        "expected": {
            "category": "delivery",
            "reason": "on_time_delivery",
            "sentiment": "positive",
            "urgency": "low",
            "product_name": None,
            "order_id": None
        }
    },
    {
        "id": "R02",
        "text": "У нового рюкзака с первого дня заедает молния. Хочу заменить его.",
        "expected": {
            "category": "product",
            "reason": "defect",
            "sentiment": "negative",
            "urgency": "medium",
            "product_name": "рюкзак",
            "order_id": None
        }
    },
    {
        "id": "R03",
        "text": "Коробка пришла вся мятая, дарить в ней было стыдно. Сам товар цел.",
        "expected": {
            "category": "packaging",
            "reason": "damaged_packaging",
            "sentiment": "negative",
            "urgency": "low",
            "product_name": None,
            "order_id": None
        }
    },
    {
        "id": "R04",
        "text": "За такую цену комплект просто отличный. Очень выгодная покупка.",
        "expected": {
            "category": "price",
            "reason": "good_value",
            "sentiment": "positive",
            "urgency": "low",
            "product_name": None,
            "order_id": None
        }
    },
    {
        "id": "R05",
        "text": "Возврат приняли, но деньги уже две недели не пришли. Прошу перечислить их до завтра.",
        "expected": {
            "category": "returns",
            "reason": "refund_delay",
            "sentiment": "negative",
            "urgency": "high",
            "product_name": None,
            "order_id": None
        }
    },
    {
        "id": "R06",
        "text": "Проблему уже решили, но оператор разговаривал со мной грубо. Больше к вам не обращусь.",
        "expected": {
            "category": "service",
            "reason": "poor_service",
            "sentiment": "negative",
            "urgency": "low",
            "product_name": None,
            "order_id": None
        }
    },
    {
        "id": "R07",
        "text": "Кроссовки удобные, но главный минус — их привезли на три дня позже обещанного.",
        "expected": {
            "category": "delivery",
            "reason": "late_delivery",
            "sentiment": "mixed",
            "urgency": "low",
            "product_name": "кроссовки",
            "order_id": None
        }
    },
    {
        "id": "R08",
        "text": "Просто образцовая доставка: срок вышел три дня назад, посылки всё ещё нет.",
        "expected": {
            "category": "delivery",
            "reason": "order_not_received",
            "sentiment": "negative",
            "urgency": "medium",
            "product_name": None,
            "order_id": None
        }
    },
    {
        "id": "R09",
        "text": "При первом включении новый чайник заискрил и пошёл дым. Это опасно!",
        "expected": {
            "category": "product",
            "reason": "defect",
            "sentiment": "negative",
            "urgency": "high",
            "product_name": "чайник",
            "order_id": None
        }
    },
    {
        "id": "R10",
        "text": "В целом всё отлично!",
        "expected": {
            "category": "other",
            "reason": "unspecified",
            "sentiment": "positive",
            "urgency": "low",
            "product_name": None,
            "order_id": None
        }
    },
    {
        "id": "R11",
        "text": "Оформил возврат через личный кабинет. Заявку приняли.",
        "expected": {
            "category": "returns",
            "reason": "return_process",
            "sentiment": "neutral",
            "urgency": "low",
            "product_name": None,
            "order_id": None
        }
    },
    {
        "id": "R12",
        "text": "Ассортимент магазина разочаровал: в каталоге всего два варианта расцветки.",
        "expected": {
            "category": "other",
            "reason": "other_reason",
            "sentiment": "negative",
            "urgency": "low",
            "product_name": None,
            "order_id": None
        }
    },
    {
        "id": "R13",
        "text": "Заказ №00012345. У рюкзака заедает молния, прошу заменить его.",
        "expected": {
            "category": "product",
            "reason": "defect",
            "sentiment": "negative",
            "urgency": "medium",
            "product_name": "рюкзак",
            "order_id": "00012345"
        }
    },
    {
        "id": "R14",
        "text": "Заказ AB-0042 доставили на два дня раньше срока. Спасибо за скорость!",
        "expected": {
            "category": "delivery",
            "reason": "on_time_delivery",
            "sentiment": "positive",
            "urgency": "low",
            "product_name": None,
            "order_id": "AB-0042"
        }
    },
    {
        "id": "R15",
        "text": "Заказ #7b91. Вместо чёрной настольной лампы прислали белую. Прошу обменять.",
        "expected": {
            "category": "product",
            "reason": "item_mismatch",
            "sentiment": "negative",
            "urgency": "medium",
            "product_name": "настольная лампа",
            "order_id": "7b91"
        }
    }
]
