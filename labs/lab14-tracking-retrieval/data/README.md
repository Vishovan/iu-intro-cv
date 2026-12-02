# Данные занятия 14: трекинг и поиск

Собственная процедурная синтетика курса, seed=14. Полностью офлайн: сеть, камера,
внешние датасеты и материалы другого репозитория не нужны. Источник — `../make.py`.
Плакаты и цветовой пример адаптированы из открытых демо L14 (02/07/08);
ролик двух целей расширен до 40 кадров относительно демо 04.

В Jupyter данные создаются в памяти `make_scene()`. Для экспорта из каталога лабы:

```powershell
python make.py --output data
```

Используйте Python окружения курса: `opencv-contrib-python==4.14.0.94`.
Скрипт создаёт `scene.npz` (без pickle) и `manifest.json` с формами, dtype и суммами.
Архив использует фиксированные ZIP timestamps. Его SHA-256 относится к байтам файла;
суммы массива ниже — SHA-256 сырых C-order байтов (shape/dtype указаны в manifest).
На иной сборке OpenCV извлечение SIFT может отличаться: не подменяйте контрольные суммы.

## Состав и границы измерений

- `color_frames/color_gt`: 40 кадров с растущей эллиптической целью, BGR uint8.
- `frames/boxes_gt/visible`: 40 кадров, два постоянных размера, пропуск t=7,8 у цели 0.
  GT — xywh физических целей. При пересечении HSV-компоненты сливаются; прогноз
  не считается измерением. GT не передаётся трекеру.
- `train_images/train_desc`: шесть отдельных плакатов и готовые SIFT-дескрипторы.
- `database`: семь изображений; 0 — положительный, 1–5 — отвлекающие, 6 — перестановка 0.
- `query`, `foreign`, `blank`: перспективный положительный, чужой текстурный, пустой запрос.
- `*_xy/*_desc`: координаты и SIFT float32 (N,128), согласованные по индексам.
- `query_H`: известное преобразование database[0] → query только для независимой проверки.
  `permutation` описывает перестановку 16 блоков, не используется при поиске.
- Обучение словаря — только на train_desc; IDF — только по базе. Запрос не обучает модель.

Это стенд для понимания ассоциации и геометрии поиска плоского экземпляра;
он не оценивает качество на естественном видео, Oxford Buildings или категориях объектов.
Данные воспроизводятся локально, сгенерированные бинарные файлы в Git не требуются.

## Измеренные SHA-256

| Файл | SHA-256 |
|---|---|
| scene.npz | `0196e2bbfc49b7e088b9c5cec562d86edce0b681df48547d89ea93c4c3315f68` |

| Массив | SHA-256 C-order |
|---|---|
| blank | `72045233810e6628dc59dd614b74bcc0fd7697532662c5e7f81519e03ca54a86` |
| blank_desc | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| blank_xy | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| boxes_gt | `d39b7cba38cdfec007a7cc75508cc1d0180edd603c43c82dcc001867ffa4cdaa` |
| color_frames | `6c9224257378acdfad8f98c38d23b40c3184ba8adea7cdc65e8da331131d2d5f` |
| color_gt | `7d791e75069f724faaf632cc0054f00488e1b38fd3a4b2188c00e76fdaf11093` |
| database | `3cddc338c53f6aac9fcea2aea6d09de7d7eea3b21f2146e87f03f4a0193c72d7` |
| db0_desc | `7a96758cb492985bbe713944e022c437c789ab6cb822d86aab993d90ddacf41b` |
| db0_xy | `8b96589b57e2efad3714c48715b38a1b3a96e0f064cd8f04321e039190af78f1` |
| db1_desc | `870dcf9d17a7edadc81a5a903df106dd22d5cce64e1fe25576b779fe49738382` |
| db1_xy | `3c3fa8836b9bbe32bddcdb1ec36963c3ad8d51abcd38ae0b0a8864e558ab2845` |
| db2_desc | `26e09b50ad62573a02b6e7725850f0519ab1386a4ca21df6ee3d4cf62bf4daf3` |
| db2_xy | `35895c262a8807a80afcb5bbb9cda4f91b1fe375646e5b507b6a2c971069d15e` |
| db3_desc | `5593b048f8b27486a9da05170c2b74fec883476b179fbdb8602d10615b38b118` |
| db3_xy | `f32bdff348811425b09ed704ce799ea6cef718e305586b733f7542cf6b53602c` |
| db4_desc | `cf195b2bb03848f69a6cc60fac0c86e8a6c6cd7e18d60e3d0e0112d9761e98af` |
| db4_xy | `7b7ede82dce8cb4c2467e52e822e1b7b4d95bf8c5b1135c1c26dd9f36bd1ba64` |
| db5_desc | `8ce8d5f93f618de91d3c7d1335fc452f33f8ac0768e42e94db971d55d890ec6a` |
| db5_xy | `aba83bfc00a45018d9234bc55be70cbaac5a14f1984207dcab2a8a7e70eeb69b` |
| db6_desc | `a69a11fccef7e143cc796f099f1e5694bdfe7d6a793685319a0f2fba95ee35ce` |
| db6_xy | `cbfedcbc4fa31b2ce7d017ad343189a405f9becff333f0102d5b1379e3e990e2` |
| foreign | `da2c5a787a64b666ab8aacd68cd9830c259ed2b92ac0a60a5902450a1bf17f26` |
| foreign_desc | `04b33584bdc9753e27ef13c71431c533f45388189ffda1fc72be4e9daa6f7bdf` |
| foreign_xy | `6a0d0bd1d9e9969f84f7fa3eee4ce0a6a67f300933a55df854f1adaedeb999d3` |
| frames | `4d58c77a5fe8a12d70740235ee256fd2b26b036ded5a19853249977fc07d74d8` |
| permutation | `0f7330028917aa93819ab44ef2e3717261c5e3f421c75670064ccb526faa0126` |
| query | `18c3c9ae923c14888ab8c61371edafcc9793754cccffdbe7dec797171121f781` |
| query_H | `df1dcea9b72d6fd7fba408acf36b0082d9d5e04955fba18a7b54d943927369a1` |
| query_desc | `ba5c31ac6976223a47674e219ca8a0a3fbbbaae88eb1dc7ae4404e41eb28f44e` |
| query_xy | `c240c4cfb577417ae49d45598924fa1f156eddccab3ebc120b0157c3f6a0da44` |
| train_desc | `4fc170afb106576e0b4e027373fb5b370c4ef42c55b519b6b1d3df8a85bd759c` |
| train_images | `b6120aff52e892bb4b09970b9b8708f5aeae80f6defb91c36fd2aad005784b31` |
| visible | `41ccfb73301a888872bd1a7846323ef9c75ee029580f0d32317536ab28864241` |
