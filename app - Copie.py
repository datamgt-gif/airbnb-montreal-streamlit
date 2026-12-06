import os  # uniquement pour pouvoir charger l'image
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

# Configuration de la page
st.set_page_config(
    page_title="Investir dans la location courte durée à Montréal",
    layout="wide",
)

DOSSIER = os.path.dirname(os.path.abspath(__file__))

# Titre et image de Montréal
chemin_image = os.path.join(DOSSIER, "image_.jfif")
if os.path.exists(chemin_image):
    with st.sidebar:
        st.image(
            chemin_image,
            caption="Vue Montréal — Droits : © iStockphoto.com",
            width="stretch",
        )


import gdown

@st.cache_data
def charger_donnees():
    chemin_listings = os.path.join(DOSSIER, "reviews_clean.parquet"))
    if not os.path.exists(chemin_listings):
        url_drive = "https://drive.google.com/file/d/1mqMh-mJCrmjR0ssJbtl0NoIX4gjkW6_s/view?usp=sharing
        gdown.download(url_drive, chemin_listings, quiet=False)

    df_l = pd.read_parquet(chemin_listings)
    df_r = pd.read_parquet(os.path.join(DOSSIER, "listings_clean.parquet"))
    return df_l, df_r

df_listing, df_review = charger_donnees()

# Titre et sous-titre
st.title("Investir dans la location courte durée à Montréal")
st.subheader("Analyse du marché, de la localisation et de la performance produit")

# Calcul de la date de collecte depuis df_listing
if df_listing["last_scraped"].notna().any():
    date_collecte = pd.to_datetime(df_listing["last_scraped"]).max().strftime("%d/%m/%Y")
else:
    date_collecte = "14/09/2026"

# Affichage en deux colonnes
col_source, col_date, _ = st.columns([2.2, 1.5, 2.3])
with col_source:
    st.markdown("*Source :* **Inside Airbnb — Montréal**")
with col_date:
    st.markdown(f"*Date de collecte :* **{date_collecte}**")

# Nom de la colonne du revenu estimé
col_rev = "estimated_revenue_l365d"

# Création de quelques colonnes utiles
df_listing["annonce_active"] = (df_listing["number_of_reviews_ltm"] > 0) & (
    df_listing["price"].notna()
)


def classer_hote(nb):
    if pd.isna(nb):
        return "Inconnu"
    elif nb == 1:
        return "Particulier (1 annonce)"
    elif nb <= 5:
        return "Petit investisseur (2 à 5)"
    else:
        return "Professionnel (6 et +)"


df_listing["type_hote"] = df_listing["calculated_host_listings_count"].apply(classer_hote)
df_listing["hote_multi"] = df_listing["calculated_host_listings_count"] >= 2

df_listing["duree_vs_seuil"] = np.where(
    df_listing["minimum_nights"] <= 31,
    "Courte durée (31 nuits ou moins)",
    "Moyenne durée (32 nuits et plus)",
)


def classer_licence(val):
    texte = str(val)
    if pd.isna(val) or texte.strip() in ["", "Missing", "nan", "None"]:
        return "Sans numéro"
    if "Quebec" in texte and "Montreal" in texte:
        return "Numéro Québec + Montréal"
    if "Quebec" in texte:
        return "Numéro Québec seulement"
    return "Numéro Montréal seulement"


df_listing["statut_licence"] = df_listing["license"].apply(classer_licence)

# Filtres dans la barre latérale
st.sidebar.header("Filtres d'exploration")

quartiers = sorted(df_listing["neighbourhood_cleansed"].dropna().unique())
quartier_choisi = st.sidebar.selectbox("Arrondissements", ["Tous"] + quartiers)

types_logement = sorted(df_listing["room_type"].dropna().unique())
types_choisis = st.sidebar.multiselect("Type de logement", types_logement, default=types_logement)

prix_min = int(df_listing["price"].dropna().min())
prix_max = int(df_listing["price"].dropna().max())
plage_prix = st.sidebar.slider(
    "Plage de prix par nuit ($ CAD)",
    min_value=prix_min,
    max_value=prix_max,
    value=(prix_min, prix_max),
)

multi_hotes_only = st.sidebar.checkbox("Hôtes multi-annonces uniquement")

# 1) NOUVEAU FILTRE : Inclure ou non les villes liées
inclure_villes_liees = st.sidebar.checkbox("Inclure les villes liées", value=True)

st.sidebar.caption("* Données Inside Airbnb pour Montréal.")

# Application des filtres
df_filtre = df_listing.copy()
if quartier_choisi != "Tous":
    df_filtre = df_filtre[df_filtre["neighbourhood_cleansed"] == quartier_choisi]
if types_choisis:
    df_filtre = df_filtre[df_filtre["room_type"].isin(types_choisis)]
df_filtre = df_filtre[
    (df_filtre["price"] >= plage_prix[0]) & (df_filtre["price"] <= plage_prix[1])
]
if multi_hotes_only:
    df_filtre = df_filtre[df_filtre["hote_multi"]]
if not inclure_villes_liees:
    df_filtre = df_filtre[df_filtre["ville_liee"] == False]

# Menu à 3 boutons en haut
st.subheader("Choisir une section :")
page = st.radio(
    "Navigation",
    ["**1. Le marché**", "**2. Où investir**", "**3. Quel produit**"],
    horizontal=True,
    label_visibility="collapsed",
)
st.markdown("---")


# ==========================================
# PAGE 1 : LE MARCHÉ
# ==========================================
if page == "**1. Le marché**":
    st.header("**1. Le marché**")

    nb_total = len(df_filtre)
    actives = df_filtre[df_filtre["annonce_active"]].copy()
    nb_actives = len(actives)
    part_actives = (nb_actives / nb_total * 100) if nb_total > 0 else 0

    nb_hotes = actives["host_id"].nunique() if len(actives) > 0 else 0
    nb_top10 = max(1, int(np.ceil(nb_hotes * 0.10))) if nb_hotes > 0 else 0

    part_multi_ann = (actives["hote_multi"].mean() * 100) if len(actives) > 0 else 0

    if len(actives) > 0 and actives[col_rev].sum() > 0:
        rev_total = actives[col_rev].sum()
        masque_multi = actives["hote_multi"]
        part_multi_rev = actives.loc[masque_multi, col_rev].sum() / rev_total * 100

        par_hote = (
            actives.groupby("host_id")
            .agg(nb_ann=("id", "count"), rev=(col_rev, "sum"))
            .sort_values("rev", ascending=False)
        )
        top10 = par_hote.head(nb_top10)
        part_top10_ann = top10["nb_ann"].sum() / par_hote["nb_ann"].sum() * 100
        part_top10_rev = top10["rev"].sum() / rev_total * 100
    else:
        part_multi_rev = 0
        part_top10_ann = 0
        part_top10_rev = 0

    c1, c2, c3 = st.columns(3)

    with c1.container(border=True):
        st.markdown("### **Annonces actives**")
        st.metric(
            label="Annonces actives",
            value=f"{nb_actives} / {nb_total}",
            delta=f"{part_actives:.1f} %",
            delta_arrow="off",
            label_visibility="collapsed",
        )

    with c2.container(border=True):
        st.markdown("### **Hôtes actifs**")
        st.metric(
            label="Hôtes actifs",
            value=f"{nb_hotes}",
            delta=f"Top 10 % : {nb_top10} hôtes",
            delta_arrow="off",
            label_visibility="collapsed",
        )

    with c3.container(border=True):
        st.markdown("### **Hôtes multi-annonce**")
        st.metric(
            label="Hôtes multi-annonce",
            value=f"{part_multi_ann:.1f} %",
            delta=f"{part_multi_rev:.1f} % du revenu",
            delta_arrow="off",
            label_visibility="collapsed",
        )

    c4, c5 = st.columns(2)
    with c4.container(border=True):
        st.markdown("### **Revenu capté par le top 10 % hôtes**")
        st.metric("Revenu capté par le top 10 % hôtes", f"{part_top10_rev:.1f} %", label_visibility="collapsed")
    with c5.container(border=True):
        st.markdown("### **Annonces détenues par le top 10 % hôtes**")
        st.metric("Annonces détenues par le top 10 % hôtes", f"{part_top10_ann:.1f} %", label_visibility="collapsed")

    g1, g2 = st.columns(2)

    with g1:
        if len(actives) > 0:
            df_grp = actives.groupby("type_hote", as_index=False).agg(
                nb_annonces=("id", "count"),
                revenu=(col_rev, "sum"),
            )
            df_grp["Part annonces (%)"] = (df_grp["nb_annonces"] / df_grp["nb_annonces"].sum() * 100).round(1)
            df_grp["Part revenu (%)"] = (df_grp["revenu"] / df_grp["revenu"].sum() * 100).round(1)

            df_long = df_grp.melt(
                id_vars=["type_hote"],
                value_vars=["Part annonces (%)", "Part revenu (%)"],
                var_name="Métrique",
                value_name="Pourcentage",
            )
            fig_hote = px.bar(
                df_long,
                x="type_hote",
                y="Pourcentage",
                color="Métrique",
                barmode="group",
                text="Pourcentage",
                title="Part des annonces et du revenu selon le type d'hôte",
                labels={"type_hote": "Type d'hôte", "Pourcentage": "%"},
            )
            fig_hote.update_traces(texttemplate="%{text:.1f} %", textposition="outside")
            st.plotly_chart(fig_hote, width="stretch")
        else:
            st.info("Aucune annonce active pour ce graphique.")

    with g2:
        ids_filtres = set(df_filtre["id"].dropna())
        df_rev_f = df_review[df_review["listing_id"].isin(ids_filtres)].copy()
        df_rev_f["date"] = pd.to_datetime(df_rev_f["date"])
        df_rev_f = df_rev_f.dropna(subset=["date"])

        # Filtrer uniquement du 01/09/2025 au 31/08/2026
        date_debut = pd.Timestamp("2025-09-01")
        date_fin = pd.Timestamp("2026-08-31 23:59:59")
        df_rev_f = df_rev_f[(df_rev_f["date"] >= date_debut) & (df_rev_f["date"] <= date_fin)]

        if len(df_rev_f) > 0:
            dernier_mois = df_rev_f["date"].max().to_period("M")
            mois_12 = pd.period_range(end=dernier_mois, periods=12, freq="M")
            counts = df_rev_f["date"].dt.to_period("M").value_counts().reindex(mois_12, fill_value=0)

            liste_mois = [str(m) for m in counts.index]

            df_saison = pd.DataFrame({
                "Mois": liste_mois,
                "Avis": counts.values,
                "Saison": [
                    "Été (juin-sept.)" if m.month in [6, 7, 8, 9] else "Autre"
                    for m in counts.index
                ],
            })
            fig_saison = px.bar(
                df_saison,
                x="Mois",
                y="Avis",
                color="Saison",
                category_orders={"Mois": liste_mois},
                title="Évolution des avis sur 12 mois",
            )
            st.plotly_chart(fig_saison, width="stretch")


# PAGE 2 : OÙ INVESTIR (ANNONCES ACTIVES UNIQUEMENT)
elif page == "**2. Où investir**":
    st.header("**2. Où investir**")
    st.caption("Périmètre : annonces actives uniquement — comparaison des arrondissements & cadre légale")

    # 2) Uniquement les annonces actives
    actives_p2 = df_filtre[df_filtre["annonce_active"]].copy()

    g1, g2 = st.columns(2)

    with g1:
        df_quartiers = (
            actives_p2[actives_p2["neighbourhood_cleansed"].notna()]
            .groupby("neighbourhood_cleansed", as_index=False)
            .agg(
                nb_annonces=("id", "count"),
                revenu_median=(col_rev, "median"),
            )
        )
        # Garder uniquement les arrondissements ayant au moins 30 annonces actives
        df_quartiers = (
            df_quartiers[df_quartiers["nb_annonces"] >= 30]
            .sort_values("revenu_median", ascending=False)
            .head(10)
        )
        if len(df_quartiers) > 0:
            fig_q = px.bar(
                df_quartiers.sort_values("revenu_median", ascending=True),
                x="revenu_median",
                y="neighbourhood_cleansed",
                orientation="h",
                color="nb_annonces",
                text="revenu_median",
                title="Top 10 arrondissements (revenu annuel médian — annonces actives)",
                labels={
                    "revenu_median": "Revenu médian ($ CAD)",
                    "neighbourhood_cleansed": "Arrondissement",
                    "nb_annonces": "Nb annonces",
                },
            )
            fig_q.update_traces(texttemplate="%{text:,.0f} $", textposition="outside")
            st.plotly_chart(fig_q, width="stretch")

    with g2:
        if len(actives_p2) > 0:
            df_legal = (
                actives_p2.groupby(["duree_vs_seuil", "statut_licence"], as_index=False)
                .size()
                .rename(columns={"size": "nb_annonces"})
            )
            fig_legal = px.bar(
                df_legal,
                x="duree_vs_seuil",
                y="nb_annonces",
                color="statut_licence",
                barmode="stack",
                title="Durée minimale et statut de licence (annonces actives)",
                labels={"duree_vs_seuil": "Durée", "nb_annonces": "Annonces"},
            )
            st.plotly_chart(fig_legal, width="stretch")

    df_carte_mtl = actives_p2[
        actives_p2["latitude"].notna()
        & actives_p2["longitude"].notna()
        & actives_p2[col_rev].notna()
        & (actives_p2[col_rev] > 0)
    ].copy()

    if len(df_carte_mtl) > 0:
        seuil_min = df_carte_mtl[col_rev].quantile(0.05)
        seuil_max = df_carte_mtl[col_rev].quantile(0.90)

        fig_carte = px.scatter_map(
            df_carte_mtl,
            lat="latitude",
            lon="longitude",
            color=col_rev,
            color_continuous_scale="YlOrRd",
            range_color=[seuil_min, seuil_max],
            hover_name="neighbourhood_cleansed",
            hover_data={
                col_rev: ":.0f",
                "latitude": False,
                "longitude": False,
                "price": True,
                "accommodates": True,
            },
            zoom=11.6,
            center={"lat": 45.5017, "lon": -73.5673},
            map_style="carto-positron",
            title="Annonces actives selon le revenu annuel estimé ($ CAD)",
            labels={
                col_rev: "Revenu annuel estimé ($ CAD)",
                "price": "Prix / nuit ($ CAD)",
                "accommodates": "Capacité (pers.)",
                "neighbourhood_cleansed": "Arrondissement",
            },
        )

        fig_carte.update_traces(marker={"size": 7, "opacity": 0.65})
        fig_carte.update_layout(height=850)
        st.plotly_chart(fig_carte, width="stretch")
    else:
        st.info("Aucune annonce active avec coordonnées et revenu positif sur ce filtre.")



# PAGE 3 : QUEL PRODUIT (ANNONCES ACTIVES UNIQUEMENT)

elif page == "**3. Quel produit**":
    st.header("**3. Quel produit**")
    st.caption("Périmètre : annonces actives uniquement — arbitrage prix/occupation et impact des équipements.")
    
    # 2) Uniquement les annonces actives
    actives_p3 = df_filtre[df_filtre["annonce_active"]].copy()

    if len(actives_p3) == 0:
        st.info("Aucune annonce active ne correspond aux filtres.")
    else:
        prix_med = actives_p3["price"].median()
        rev_med = actives_p3[col_rev].median()

        occ = (pd.to_numeric(actives_p3["estimated_occupancy_l365d"], errors="coerce") / 365) * 100
        occ = occ.clip(0, 70)
        occ_med = occ.median()

        m1, m2, m3 = st.columns(3)
        with m1.container(border=True):
            st.markdown("### **Prix médian / nuit**")
            st.metric("Prix médian / nuit", f"{prix_med:,.0f} $", label_visibility="collapsed")
        with m2.container(border=True):
            st.markdown("### **Revenu annuel médian**")
            st.metric("Revenu annuel médian", f"{rev_med:,.0f} $", label_visibility="collapsed")
        with m3.container(border=True):
            st.markdown("### **Occupation médiane**")
            st.metric("Occupation médiane", f"{occ_med:.1f} %", label_visibility="collapsed")

        g1, g2 = st.columns(2)

        with g1:
            df_arb = actives_p3.copy()
            df_arb["occ"] = occ
            df_arb = df_arb[df_arb["price"].notna() & df_arb["occ"].notna() & (df_arb["price"] > 0)]
            df_arb = df_arb[df_arb["price"] <= df_arb["price"].quantile(0.95)]

            df_arb["tranche_occ"] = pd.cut(
                df_arb["occ"],
                bins=[-0.1, 20, 40, 60, 70],
                labels=["0–20 %", "20–40 %", "40–60 %", "60–70 %"],
            )
            df_tr = (
                df_arb.groupby("tranche_occ", observed=False, as_index=False)
                .agg(prix_median=("price", "median"), nb_annonces=("price", "count"))
            )
            fig_arb = px.bar(
                df_tr,
                x="tranche_occ",
                y="prix_median",
                color="nb_annonces",
                color_continuous_scale="Turbo",
                text="prix_median",
                title="Prix médian par tranche d'occupation (annonces actives)",
                labels={"tranche_occ": "Occupation", "prix_median": "Prix / nuit ($ CAD)"},
            )
            fig_arb.update_traces(texttemplate="%{text:,.0f} $", textposition="outside")
            st.plotly_chart(fig_arb, width="stretch")

        with g2:
            equipements = {
                "Climatisation": ["air conditioning"],
                "Lave-vaisselle": ["dishwasher"],
                "Arrivée autonome": ["self check-in", "lockbox", "smart lock", "keypad"],
                "Parking (on premises)": ["parking on premises", "free parking on premises", "paid parking on premises"],
            }

            resultats = []
            texte_amenities = actives_p3["amenities"].astype(str).str.lower()

            for nom_eq, mots in equipements.items():
                masque = pd.Series(False, index=actives_p3.index)
                for mot in mots:
                    masque = masque | texte_amenities.str.contains(mot, regex=False)

                rev_avec = actives_p3.loc[masque, col_rev].median()
                rev_sans = actives_p3.loc[~masque, col_rev].median()

                if masque.sum() >= 10 and pd.notna(rev_avec) and pd.notna(rev_sans) and rev_sans > 0:
                    ecart_pct = (rev_avec - rev_sans) / rev_sans * 100
                    resultats.append({"Équipement": nom_eq, "Écart (%)": round(ecart_pct, 1)})

            if resultats:
                df_eq = pd.DataFrame(resultats).sort_values("Écart (%)", ascending=True)
                fig_eq = px.bar(
                    df_eq,
                    x="Écart (%)",
                    y="Équipement",
                    orientation="h",
                    text="Écart (%)",
                    title="Écart de revenu médian avec équipement (% — annonces actives)",
                )
                fig_eq.update_traces(texttemplate="%{text:+.1f} %", textposition="outside")
                st.plotly_chart(fig_eq, width="stretch")