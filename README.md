
# 📘 Pipeline de Données Local – Data Lake, Data Warehouse et NoSQL

Ce projet illustre un mini-pipeline de données local pour un module de **Développement Cloud pour la Data Science**.

## 📂 Contenu du dépôt

- **pipeline_donnees_local.db** : Base de données SQLite contenant deux tables :
  - `ventes` : Données de ventes (Date, Produit, Quantité, PrixUnitaire, Ville)
  - `clients` : Données clients (Nom, Email, Ville, Statut)

## 🧩 Objectif pédagogique

- Illustrer le stockage structuré dans un environnement **Data Warehouse local**.
- Permettre des requêtes SQL pour l’analyse de données.
- Servir de source pour un TP sur l’intégration avec un **Data Lake** et une base **NoSQL**.

## ⚙️ Exemple de requêtes

```sql
-- Afficher les ventes par ville
SELECT Ville, SUM(Quantité * PrixUnitaire) AS ChiffreAffaires
FROM ventes
GROUP BY Ville;

-- Joindre ventes et clients
SELECT v.Date, v.Produit, c.Nom, c.Ville
FROM ventes v
JOIN clients c ON v.Ville = c.Ville;
```

## 👩‍💻 Auteur
**Béchir Ben Gouissem** – Master Data Science 2024/2025, FSB.
