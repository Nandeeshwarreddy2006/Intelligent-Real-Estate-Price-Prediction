"""Module 16: Live Data & Feature Studio — interactive record & feature manager with auto-retrain."""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd
import streamlit as st

from src.data_generator import CITY_PROFILES, DEFAULT_AMENITIES, TARGET_COLUMN


def render_live_data_feature_studio(
    retrain_fn: Callable[[bool], None],
    reset_fn: Callable[[], None],
) -> None:
    """Render the interactive Data & Feature Studio panel with live model retraining."""
    raw_df: pd.DataFrame = st.session_state["raw_df"]
    custom_features = st.session_state.setdefault("custom_features", {})

    st.markdown(
        """
        <div class="glass-card" style="border-left: 5px solid #4F46E5; background: linear-gradient(135deg, rgba(255,255,255,0.96), rgba(238,242,255,0.75));">
          <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px;">
            <div>
              <span class="badge-indigo">MODULE 16 • LIVE STUDIO</span>
              <h3 style="margin:6px 0 2px 0; color:#0F172A;">⚡ Live Data & Feature Manager Studio</h3>
              <p style="margin:0; color:#475569; font-size:0.88rem;">
                Add, edit, or delete property records and engineer custom features on the fly. All ML models, KPIs, and predictions retrain & sync automatically.
              </p>
            </div>
            <span class="live-pill-light"><span class="pulse-dot"></span> Auto-Retrain Sync Active</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_add, tab_grid, tab_feat = st.tabs(
        [
            "➕ Quick-Add Property Record",
            "📝 Edit / Delete Rows (Live Grid)",
            "🧩 Add / Remove Custom Features",
        ]
    )

    with tab_add:
        with st.form("studio_add_record_form", clear_on_submit=False):
            c1, c2, c3, c4 = st.columns(4)
            city = c1.selectbox("City", list(CITY_PROFILES.keys()), key="studio_city")
            locality = c2.selectbox(
                "Locality", CITY_PROFILES[city]["localities"], key="studio_locality"
            )
            ptype = c3.selectbox(
                "Property Type",
                ["Apartment", "Independent House", "Villa", "Penthouse"],
                key="studio_ptype",
            )
            furnishing = c4.selectbox(
                "Furnishing Status",
                ["Unfurnished", "Semi-Furnished", "Fully Furnished"],
                key="studio_furn",
            )

            c5, c6, c7, c8 = st.columns(4)
            area = c5.number_input("Area (Sq. Ft.)", 350, 10000, 1450, step=50)
            bhk = c6.number_input("BHK", 1, 8, 3, step=1)
            baths = c7.number_input("Bathrooms", 1, 8, 3, step=1)
            age = c8.number_input("Property Age (Years)", 0.0, 50.0, 3.0, step=0.5)

            c9, c10, c11, c12 = st.columns(4)
            metro = c9.number_input("Distance to Metro (km)", 0.1, 30.0, 1.5, step=0.1)
            floor = c10.number_input("Floor Number", 0, 50, 6, step=1)
            total_floors = c11.number_input("Total Floors", 1, 60, 14, step=1)
            parking = c12.number_input("Parking Slots", 0, 5, 1, step=1)

            a_cols = st.columns(len(DEFAULT_AMENITIES) + 1)
            amenity_vals = {}
            for idx, am in enumerate(DEFAULT_AMENITIES):
                amenity_vals[am] = int(a_cols[idx].checkbox(am.replace("_", " "), value=True))
            price_val = a_cols[-1].number_input(
                "Sale Price (₹ Lakhs)", min_value=10.0, max_value=3000.0, value=135.0, step=2.5
            )

            # Custom feature inputs if user added any
            custom_vals = {}
            if custom_features:
                st.markdown("**Custom Engineered Features**")
                cf_cols = st.columns(min(4, len(custom_features)))
                for i, (cf_name, cf_meta) in enumerate(custom_features.items()):
                    col_widget = cf_cols[i % len(cf_cols)]
                    if cf_meta["kind"] == "Binary Amenity (0/1)":
                        custom_vals[cf_name] = int(col_widget.checkbox(cf_name.replace("_", " "), value=1))
                    else:
                        custom_vals[cf_name] = float(
                            col_widget.number_input(
                                cf_name.replace("_", " "),
                                value=float(cf_meta["default"]),
                            )
                        )

            submitted = st.form_submit_button(
                "🚀 Add Property & Retrain Models", type="primary", use_container_width=True
            )
            if submitted:
                new_id = f"PROP-{10001 + len(raw_df) + np.random.randint(100, 999)}"
                new_row = {
                    "Property_ID": new_id,
                    "City": city,
                    "Locality": locality,
                    "Property_Type": ptype,
                    "Area_SqFt": float(area),
                    "BHK": int(bhk),
                    "Bathrooms": int(baths),
                    "Property_Age_Years": float(age),
                    "Distance_Metro_km": float(metro),
                    "Floor_Number": int(floor),
                    "Total_Floors": int(max(total_floors, floor)),
                    "Parking_Slots": int(parking),
                    "Furnishing_Status": furnishing,
                    **amenity_vals,
                    **custom_vals,
                    TARGET_COLUMN: float(price_val),
                }
                # Ensure all columns exist in new_row
                for col in raw_df.columns:
                    if col not in new_row:
                        new_row[col] = 0
                updated = pd.concat([pd.DataFrame([new_row]), raw_df], ignore_index=True)
                st.session_state["raw_df"] = updated
                retrain_fn(True)
                st.success(f"Added {new_id} ({city} — {locality}) and retrained all models!")

    with tab_grid:
        st.caption(
            "Edit any cell directly below or add/delete rows using the grid toolbar, then click **Sync Grid & Retrain**."
        )
        preview_limit = st.slider("Rows displayed in live editor", 25, min(500, len(raw_df)), min(100, len(raw_df)), step=25)
        head_df = raw_df.head(preview_limit).copy()
        edited_head = st.data_editor(
            head_df,
            num_rows="dynamic",
            use_container_width=True,
            height=330,
            key="studio_live_data_editor",
        )
        col_g1, col_g2 = st.columns([3, 1])
        if col_g1.button("🔄 Sync Grid Edits & Retrain Models", type="primary", use_container_width=True):
            tail_df = raw_df.iloc[preview_limit:].copy()
            combined = pd.concat([edited_head, tail_df], ignore_index=True)
            st.session_state["raw_df"] = combined
            retrain_fn(True)
            st.success(f"Synced {len(combined):,} records and retrained active ML pipelines!")
        if col_g2.button("↩ Reset Default Dataset", use_container_width=True):
            reset_fn()
            st.info("Restored default housing dataset and retrained baseline models.")

    with tab_feat:
        fc1, fc2 = st.columns([1.3, 1])
        with fc1:
            with st.form("studio_add_feature_form"):
                feat_name = st.text_input(
                    "New Feature Name (letters/underscores)",
                    placeholder="e.g., EV_Charging_Station or Solar_Roof_Score",
                )
                feat_kind = st.selectbox(
                    "Feature Type",
                    ["Binary Amenity (0/1)", "Numeric Score / Metric"],
                )
                feat_default = st.number_input("Baseline / Default Value", value=1.0, step=0.5)
                price_impact = st.slider(
                    "Market Signal Strength (synthetic correlation when backfilling existing rows)",
                    min_value=0.0,
                    max_value=1.0,
                    value=0.35,
                    step=0.05,
                )
                add_feat_btn = st.form_submit_button(
                    "✨ Add Feature & Retrain Models", type="primary", use_container_width=True
                )
                if add_feat_btn:
                    clean_name = "".join(
                        ch if (ch.isalnum() or ch == "_") else "_" for ch in feat_name.strip()
                    )
                    if not clean_name:
                        st.warning("Please enter a valid feature name.")
                    elif clean_name in raw_df.columns:
                        st.warning(f"Feature `{clean_name}` already exists in the dataset.")
                    else:
                        rng = np.random.default_rng(len(raw_df) + len(clean_name))
                        df_mod = raw_df.copy()
                        price_norm = (
                            df_mod[TARGET_COLUMN].fillna(df_mod[TARGET_COLUMN].median())
                            / df_mod[TARGET_COLUMN].median()
                        )
                        if feat_kind == "Binary Amenity (0/1)":
                            probs = np.clip(0.35 + price_impact * (price_norm - 1.0), 0.05, 0.95)
                            df_mod[clean_name] = rng.binomial(1, probs)
                        else:
                            df_mod[clean_name] = np.round(
                                feat_default * (1.0 + price_impact * (price_norm - 1.0))
                                + rng.normal(0, 0.15 * max(1.0, abs(feat_default)), size=len(df_mod)),
                                2,
                            )
                        st.session_state["raw_df"] = df_mod
                        custom_features[clean_name] = {
                            "kind": feat_kind,
                            "default": float(feat_default),
                        }
                        retrain_fn(True)
                        st.success(f"Added `{clean_name}` across all {len(df_mod):,} rows and retrained models!")

        with fc2:
            st.markdown("**Manage Active Custom Features**")
            protected = {
                "Property_ID",
                "City",
                "Locality",
                "Property_Type",
                "Area_SqFt",
                "BHK",
                "Bathrooms",
                "Property_Age_Years",
                "Distance_Metro_km",
                "Floor_Number",
                "Total_Floors",
                "Parking_Slots",
                "Furnishing_Status",
                TARGET_COLUMN,
            }
            removable = [c for c in raw_df.columns if c not in protected]
            target_rm = st.multiselect(
                "Select optional/custom features to remove",
                options=removable,
                default=[],
            )
            if st.button("🗑️ Remove Selected Features & Retrain", use_container_width=True):
                if target_rm:
                    st.session_state["raw_df"] = raw_df.drop(columns=target_rm)
                    for col in target_rm:
                        custom_features.pop(col, None)
                    retrain_fn(True)
                    st.success(f"Removed {', '.join(target_rm)} and retrained models!")
                else:
                    st.info("Select at least one feature to remove.")
