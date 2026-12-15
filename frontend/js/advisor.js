(function () {
    "use strict";

    const MODE_HEADINGS = {
        Alternative_Water_Utilization: "Alternative Water Utilization",
        Targeted_Corrective_Treatment: "Recommended Water Treatment",
        Corrective_Assessment_And_Verification_Override: "Corrective Water Treatment Required",
        Final_Drinking_Preparation_And_Verification: "Drinking Water Preparation",
    };

    const state = {
        selectedSampleId: null,
        selectedSampleDate: null,
        selectedWaterBody: null,
        selectedSource: null,
        selectedYear: null,
        selectedMonthLabel: null,
        candidateSamples: [],
        requestToken: 0,
        abortController: null,
        isGenerating: false,
    };

    function getPanelEl() {
        return document.getElementById("advisorPanel");
    }

    function createEl(tag, className, text) {
        const el = document.createElement(tag);
        if (className) {
            el.className = className;
        }
        if (text !== undefined && text !== null) {
            el.textContent = String(text);
        }
        return el;
    }

    function sanitizeHttpUrl(rawUrl) {
        if (typeof rawUrl !== "string" || !rawUrl.trim()) {
            return null;
        }
        try {
            const parsed = new URL(rawUrl.trim());
            if (parsed.protocol === "http:" || parsed.protocol === "https:") {
                return parsed.href;
            }
        } catch (err) {
            return null;
        }
        return null;
    }

    function getCategoryBadgeClass(label) {
        if (label === "Safe") {
            return "badge-safe";
        }
        if (label === "Moderate") {
            return "badge-moderate";
        }
        if (label === "Critical" || label === "Unsafe") {
            return "badge-critical";
        }
        return "badge-unclassified";
    }

    function formatDisplayTimestamp(isoStr) {
        if (!isoStr || typeof isoStr !== "string") {
            return "";
        }
        return isoStr.replace("T", " ").slice(0, 19);
    }

    function abortActiveRequest() {
        if (state.abortController) {
            try {
                state.abortController.abort();
            } catch (err) {
                // Ignore abort cleanup error
            }
            state.abortController = null;
        }
        state.isGenerating = false;
    }

    function clearSelection() {
        state.requestToken += 1;
        abortActiveRequest();
        state.selectedSampleId = null;
        state.selectedSampleDate = null;
        state.selectedWaterBody = null;
        state.selectedSource = null;
        state.selectedYear = null;
        state.selectedMonthLabel = null;
        state.candidateSamples = [];

        const panelEl = getPanelEl();
        if (panelEl) {
            panelEl.hidden = true;
            panelEl.replaceChildren();
        }
    }

    function renderPanelShell(options) {
        const opts = options || {};
        const panelEl = getPanelEl();
        if (!panelEl) {
            return null;
        }
        panelEl.hidden = false;
        panelEl.replaceChildren();

        const header = createEl("div", "advisor-header");
        const titleGroup = createEl("div", "advisor-title-group");
        const heading = createEl(
            "h2",
            "",
            "AI Water Utilization & Treatment Advisor"
        );
        heading.id = "advisorPanelHeading";
        titleGroup.appendChild(heading);

        const metaParts = [];
        if (state.selectedWaterBody) {
            const locText = state.selectedSource
                ? state.selectedWaterBody + " (" + state.selectedSource + ")"
                : state.selectedWaterBody;
            metaParts.push(locText);
        }
        if (state.selectedSampleDate) {
            metaParts.push("Sample Date: " + state.selectedSampleDate);
        } else if (state.selectedMonthLabel && state.selectedYear) {
            metaParts.push(state.selectedMonthLabel + " " + state.selectedYear);
        }
        if (state.selectedSampleId !== null) {
            metaParts.push("Sample ID: #" + state.selectedSampleId);
        }
        if (metaParts.length > 0) {
            titleGroup.appendChild(
                createEl("p", "advisor-sample-meta", metaParts.join(" · "))
            );
        }
        header.appendChild(titleGroup);

        if (opts.cacheBadgeText) {
            header.appendChild(
                createEl("span", "advisor-cache-meta", opts.cacheBadgeText)
            );
        }
        panelEl.appendChild(header);

        const liveRegion = createEl("div", "visually-hidden");
        liveRegion.id = "advisorLiveStatus";
        liveRegion.setAttribute("aria-live", "polite");
        if (opts.liveAnnouncement) {
            liveRegion.textContent = opts.liveAnnouncement;
        }
        panelEl.appendChild(liveRegion);

        const bodyEl = createEl("div", "advisor-results");
        panelEl.appendChild(bodyEl);
        return bodyEl;
    }

    function buildGenerateActionControls(instructionText, buttonLabel) {
        const wrap = createEl("div", "advisor-actions");
        const btn = createEl(
            "button",
            "advisor-generate-btn",
            buttonLabel || "Generate AI Recommendations"
        );
        btn.type = "button";
        btn.id = "advisorGenerateBtn";
        btn.disabled = Boolean(state.isGenerating);
        btn.addEventListener("click", function () {
            if (!state.isGenerating && state.selectedSampleId !== null) {
                triggerRecommendationGeneration(state.selectedSampleId);
            }
        });
        wrap.appendChild(btn);

        if (instructionText) {
            wrap.appendChild(createEl("p", "advisor-instruction", instructionText));
        }
        return wrap;
    }

    function renderAmbiguousSamplePicker(data) {
        const bodyEl = renderPanelShell({
            liveAnnouncement:
                "Multiple samples found for this month. Please select a specific sample.",
        });
        if (!bodyEl) {
            return;
        }

        const msg = createEl(
            "div",
            "advisor-banner advisor-banner-info",
            data.ambiguity_reason ||
                "Multiple water samples exist for this month. Select an individual sample before requesting recommendations."
        );
        bodyEl.appendChild(msg);

        const pickerRow = createEl("div", "advisor-picker-row");
        const label = createEl("label", "", "Select Water Sample:");
        label.setAttribute("for", "advisorSampleSelect");

        const select = createEl("select", "advisor-select");
        select.id = "advisorSampleSelect";

        const placeholderOpt = createEl(
            "option",
            "",
            "-- Choose a sample (Date / Sample ID) --"
        );
        placeholderOpt.value = "";
        select.appendChild(placeholderOpt);

        (data.candidate_samples || []).forEach(function (item) {
            const opt = createEl(
                "option",
                "",
                item.sample_date +
                    " — Sample #" +
                    item.sample_id +
                    " (" +
                    item.prediction_status +
                    ")"
            );
            opt.value = String(item.sample_id);
            select.appendChild(opt);
        });

        select.addEventListener("change", function () {
            const chosenId = Number(select.value);
            if (!chosenId) {
                return;
            }
            const matched = (state.candidateSamples || []).find(function (c) {
                return Number(c.sample_id) === chosenId;
            });
            selectIndividualSample(
                chosenId,
                matched ? matched.sample_date : null
            );
        });

        pickerRow.appendChild(label);
        pickerRow.appendChild(select);
        bodyEl.appendChild(pickerRow);
    }

    function renderLoadingState() {
        const bodyEl = renderPanelShell({});
        if (!bodyEl) {
            return;
        }
        bodyEl.appendChild(
            buildGenerateActionControls(
                "Generation request is running for the selected sample."
            )
        );

        const box = createEl("div", "advisor-loading-box");
        const spinner = createEl("progress", "advisor-spinner");
        spinner.setAttribute("aria-label", "Generating AI recommendations");
        box.appendChild(spinner);

        const textWrap = createEl("div", "");
        textWrap.appendChild(
            createEl("p", "advisor-loading-title", "Generating AI recommendations...")
        );
        textWrap.appendChild(
            createEl(
                "p",
                "advisor-loading-sub",
                "This may take a minute or longer. Existing map and district controls remain usable."
            )
        );
        box.appendChild(textWrap);
        bodyEl.appendChild(box);
    }

    function appendBulletList(parentEl, items, ordered) {
        if (!Array.isArray(items) || items.length === 0) {
            return;
        }
        const listEl = createEl(
            ordered ? "ol" : "ul",
            ordered ? "advisor-ordered-list" : "advisor-list"
        );
        items.forEach(function (entry) {
            listEl.appendChild(createEl("li", "", String(entry)));
        });
        parentEl.appendChild(listEl);
    }

    function renderCategorySection(bodyEl, rec) {
        const section = createEl("section", "advisor-section");
        section.appendChild(
            createEl("h3", "advisor-section-title", "Water Quality Category")
        );

        const strip = createEl("div", "advisor-category-strip");
        const badge = createEl(
            "span",
            "status-badge " + getCategoryBadgeClass(rec.original_ml_category),
            rec.original_ml_category || "Unknown"
        );
        strip.appendChild(badge);

        const modeText =
            MODE_HEADINGS[rec.effective_recommendation_mode] ||
            rec.effective_recommendation_mode ||
            "";
        strip.appendChild(
            createEl(
                "span",
                "advisor-mode-note",
                "Sample ML Category (Random Forest) · Advisory Mode: " + modeText
            )
        );
        if (rec.prediction_source === "in_memory_random_forest_inference") {
            strip.appendChild(
                createEl("span", "advisor-card-tag", "Pending DB prediction resolved read-only")
            );
        }
        section.appendChild(strip);

        if (rec.override_active === true) {
            const overrideBanner = createEl("div", "advisor-banner advisor-banner-danger");
            overrideBanner.setAttribute("role", "note");
            overrideBanner.appendChild(
                createEl(
                    "strong",
                    "",
                    "Corrective treatment required despite Safe ML prediction. "
                )
            );
            overrideBanner.appendChild(
                document.createTextNode(
                    "Detected parameter exceedances take priority over statistical screening."
                )
            );
            section.appendChild(overrideBanner);
        }

        bodyEl.appendChild(section);
    }

    function renderViolationTableSection(bodyEl, rec) {
        const section = createEl("section", "advisor-section");
        const heading = createEl(
            "h3",
            "advisor-section-title",
            "Parameters Outside Acceptable Limits"
        );
        heading.id = "advisorViolationHeading";
        section.appendChild(heading);

        const rows = Array.isArray(rec.violation_table_rows)
            ? rec.violation_table_rows
            : [];

        if (rows.length === 0) {
            section.appendChild(
                createEl(
                    "div",
                    "advisor-banner advisor-banner-info",
                    rec.violation_table_empty_message ||
                        "No violations detected among assessed parameters."
                )
            );
            bodyEl.appendChild(section);
            return;
        }

        const wrapper = createEl("div", "advisor-table-wrapper");
        wrapper.tabIndex = 0;
        wrapper.setAttribute("role", "region");
        wrapper.setAttribute("aria-labelledby", "advisorViolationHeading");

        const table = createEl("table", "advisor-table");
        const caption = createEl(
            "caption",
            "visually-hidden",
            "Assessed parameters outside acceptable BIS or WHO limits"
        );
        table.appendChild(caption);

        const thead = createEl("thead", "");
        const headRow = createEl("tr", "");
        ["Parameter", "Recorded Value", "Acceptable Limit", "Permissible Limit"].forEach(
            function (colName) {
                const th = createEl("th", "", colName);
                th.setAttribute("scope", "col");
                headRow.appendChild(th);
            }
        );
        thead.appendChild(headRow);
        table.appendChild(thead);

        const tbody = createEl("tbody", "");
        rows.forEach(function (row) {
            const tr = createEl("tr", "");

            const paramTh = createEl("th", "");
            paramTh.setAttribute("scope", "row");
            paramTh.appendChild(createEl("div", "", row.parameter_name || ""));
            const isRed = row.violation_severity === "red";
            const sevLabel = isRed
                ? "High Severity (Beyond Permissible / Health Limit)"
                : "Moderate Advisory (Beyond Acceptable, Within Permissible)";
            paramTh.appendChild(
                createEl(
                    "span",
                    "advisor-severity-tag " + (isRed ? "severity-red" : "severity-yellow"),
                    sevLabel
                )
            );
            tr.appendChild(paramTh);

            const valTd = createEl("td", "");
            valTd.dataset.colLabel = "Recorded Value";
            const unitStr = row.measurement_unit ? " " + row.measurement_unit : "";
            valTd.appendChild(
                createEl("div", "", String(row.recorded_value) + unitStr)
            );
            if (row.measurement_unit_verification_status === "assumed") {
                valTd.appendChild(
                    createEl("span", "advisor-provisional-tag", "Provisional (Assumed Unit)")
                );
            }
            tr.appendChild(valTd);

            const accTd = createEl(
                "td",
                "",
                row.applicable_acceptable_limit_or_range || "—"
            );
            accTd.dataset.colLabel = "Acceptable Limit";
            tr.appendChild(accTd);

            const permTd = createEl("td", "", row.permissible_limit || "No relaxation");
            permTd.dataset.colLabel = "Permissible Limit";
            tr.appendChild(permTd);

            tbody.appendChild(tr);
        });
        table.appendChild(tbody);
        wrapper.appendChild(table);
        section.appendChild(wrapper);

        const legend = createEl("div", "advisor-legend");
        legend.appendChild(
            createEl(
                "span",
                "",
                "Red = Beyond permissible/health limit; Yellow = Beyond acceptable limit within permissible bounds."
            )
        );
        section.appendChild(legend);

        if (
            Array.isArray(rec.conditional_operational_guidance) &&
            rec.conditional_operational_guidance.length > 0
        ) {
            const guidanceTexts = rec.conditional_operational_guidance.map(function (g) {
                return (
                    (g.parameter || "pH") +
                    " (" +
                    g.recorded_value +
                    "): operational monitoring note only (within BIS limits)."
                );
            });
            section.appendChild(
                createEl(
                    "p",
                    "advisor-table-note",
                    guidanceTexts.join(" ")
                )
            );
        }

        bodyEl.appendChild(section);
    }

    function condenseLegacyStepText(text) {
        if (!text || typeof text !== "string") {
            return "";
        }
        let cleaned = text
            .replace(/\s*\([^)]{30,}\)/g, "")
            .replace(/\s+/g, " ")
            .trim();
        if (cleaned.length > 165) {
            const sentenceEnd = cleaned.indexOf(". ");
            if (sentenceEnd > 25 && sentenceEnd <= 165) {
                cleaned = cleaned.slice(0, sentenceEnd + 1);
            } else {
                const cut = cleaned.lastIndexOf(" ", 160);
                cleaned = cleaned
                    .slice(0, cut > 40 ? cut : 160)
                    .replace(/\b(?:or|and|with|for|to|of|in|by|via|from|the|a|an)\s*$/i, "")
                    .replace(/[;,:.\s]+$/, "") + ".";
            }
        }
        return cleaned;
    }

    function extractConciseActionBullets(item, options) {
        const opts = options || {};
        const maxBullets = opts.maxBullets || 4;
        const rawList = [];

        if (Array.isArray(item.concise_process_steps) && item.concise_process_steps.length > 0) {
            item.concise_process_steps.forEach(function (stepText) {
                rawList.push(String(stepText || "").trim());
            });
        } else if (
            Array.isArray(item.resolved_process_steps) &&
            item.resolved_process_steps.length > 0
        ) {
            item.resolved_process_steps.forEach(function (stepObj) {
                const text = stepObj && (stepObj.concise_instruction || condenseLegacyStepText(stepObj.instruction));
                if (text) {
                    rawList.push(String(text).trim());
                }
            });
        } else if (Array.isArray(item.process_steps) && item.process_steps.length > 0) {
            item.process_steps.forEach(function (stepText) {
                const text = condenseLegacyStepText(stepText);
                if (text) {
                    rawList.push(text);
                }
            });
        }

        if (rawList.length === 0 && opts.fallbackPretreatment && Array.isArray(item.necessary_pretreatment)) {
            item.necessary_pretreatment.forEach(function (txt) {
                const text = condenseLegacyStepText(txt);
                if (text) {
                    rawList.push(text);
                }
            });
        }

        // For 1-step utilization applications, surface the primary restriction concisely as a second bullet.
        if (opts.appendRestrictionIfSingle && rawList.length === 1) {
            const restrictions = Array.isArray(item.authoritative_restrictions) && item.authoritative_restrictions.length > 0
                ? item.authoritative_restrictions
                : item.restrictions;
            if (Array.isArray(restrictions) && restrictions.length > 0) {
                const restText = condenseLegacyStepText(restrictions[0]);
                if (restText) {
                    rawList.push(restText);
                }
            }
        }

        const deduped = [];
        const seen = new Set();
        rawList.forEach(function (entry) {
            const norm = entry.toLowerCase();
            if (entry && !seen.has(norm) && deduped.length < maxBullets) {
                seen.add(norm);
                deduped.push(entry);
            }
        });
        return deduped;
    }

    function getComplianceNoticeText(rec) {
        if (rec && rec.compliance_notice) {
            return rec.compliance_notice;
        }
        if (rec && rec.effective_recommendation_mode === "Alternative_Water_Utilization") {
            return "Critical water is not suitable for drinking; non-potable uses require pretreatment and verified compliance.";
        }
        return "Drinking water supply requires verified laboratory compliance (including microbiological E. coli testing and regulatory limit checks).";
    }

    function renderRecommendationsSection(bodyEl, rec) {
        const aiRec = rec.ai_recommendations;
        if (!aiRec || typeof aiRec !== "object") {
            return;
        }

        const mode = rec.effective_recommendation_mode;
        const section = createEl("section", "advisor-section");
        section.appendChild(
            createEl(
                "h3",
                "advisor-section-title",
                MODE_HEADINGS[mode] || "Recommendations"
            )
        );

        if (mode === "Corrective_Assessment_And_Verification_Override") {
            section.appendChild(
                createEl(
                    "p",
                    "advisor-table-note",
                    "Priority corrective treatment for detected exceedances prior to drinking-water preparation."
                )
            );
        }

        if (mode === "Alternative_Water_Utilization") {
            if (aiRec.specialist_assessment_required) {
                section.appendChild(
                    createEl(
                        "div",
                        "advisor-banner advisor-banner-warning",
                        "Non-potable reuse only — site pretreatment and laboratory verification are required before use."
                    )
                );
            }

            const grid = createEl("div", "advisor-cards-grid");
            const seenApps = new Set();
            (aiRec.candidate_applications || []).forEach(function (cand) {
                const dedupKey = cand.application_id || cand.application_name;
                if (dedupKey && seenApps.has(dedupKey)) {
                    return;
                }
                if (dedupKey) {
                    seenApps.add(dedupKey);
                }

                const card = createEl("article", "advisor-card");
                const hdr = createEl("div", "advisor-card-header");
                hdr.appendChild(
                    createEl(
                        "h4",
                        "advisor-card-title",
                        cand.application_name || "Non-Potable Reuse Option"
                    )
                );
                hdr.appendChild(createEl("span", "advisor-card-tag", "Requires pretreatment"));
                card.appendChild(hdr);

                const bullets = extractConciseActionBullets(cand, {
                    maxBullets: 4,
                    fallbackPretreatment: true,
                    appendRestrictionIfSingle: true,
                });
                if (bullets.length > 0) {
                    appendBulletList(card, bullets, false);
                }
                grid.appendChild(card);
            });
            section.appendChild(grid);
        } else if (
            mode === "Targeted_Corrective_Treatment" ||
            mode === "Corrective_Assessment_And_Verification_Override"
        ) {
            const grid = createEl("div", "advisor-cards-grid");
            const seenMethods = new Set();
            (aiRec.recommended_treatments || []).forEach(function (trt) {
                const dedupKey = trt.method_id || trt.treatment_method;
                if (dedupKey && seenMethods.has(dedupKey)) {
                    return;
                }
                if (dedupKey) {
                    seenMethods.add(dedupKey);
                }

                const card = createEl("article", "advisor-card");
                const hdr = createEl("div", "advisor-card-header");
                hdr.appendChild(
                    createEl(
                        "h4",
                        "advisor-card-title",
                        (trt.parameter_name ? trt.parameter_name + ": " : "") +
                            (trt.treatment_method || "Corrective Treatment")
                    )
                );
                card.appendChild(hdr);

                const bullets = extractConciseActionBullets(trt, { maxBullets: 4 });
                if (bullets.length > 0) {
                    appendBulletList(card, bullets, false);
                }
                grid.appendChild(card);
            });
            section.appendChild(grid);
        } else {
            const grid = createEl("div", "advisor-cards-grid");
            const rawItems = Array.isArray(aiRec.preparation_items) ? aiRec.preparation_items : [];
            const hasActionable = rawItems.some(function (it) {
                return it.protocol_id !== "PREP-SAFE-BASE-01";
            });
            const seenProtocols = new Set();

            rawItems.forEach(function (item) {
                if (hasActionable && item.protocol_id === "PREP-SAFE-BASE-01") {
                    return;
                }
                const dedupKey = item.protocol_id || item.protocol_name;
                if (dedupKey && seenProtocols.has(dedupKey)) {
                    return;
                }
                if (dedupKey) {
                    seenProtocols.add(dedupKey);
                }

                const card = createEl("article", "advisor-card");
                const hdr = createEl("div", "advisor-card-header");
                hdr.appendChild(
                    createEl(
                        "h4",
                        "advisor-card-title",
                        item.protocol_name || "Drinking Water Preparation"
                    )
                );
                card.appendChild(hdr);

                const bullets = extractConciseActionBullets(item, { maxBullets: 4 });
                if (bullets.length > 0) {
                    appendBulletList(card, bullets, false);
                }
                grid.appendChild(card);
            });
            section.appendChild(grid);
        }

        section.appendChild(
            createEl("p", "advisor-compliance-note", getComplianceNoticeText(rec))
        );
        bodyEl.appendChild(section);
    }

    function renderSupportingReferencesSection(bodyEl, rec) {
        const refsMap = rec.relevant_references || {};
        const refEntries = Object.values(refsMap);
        if (refEntries.length === 0) {
            return;
        }

        const section = createEl("section", "advisor-section");
        section.appendChild(
            createEl("h3", "advisor-section-title", "Supporting References")
        );

        const list = createEl("ul", "advisor-ref-list");
        refEntries.forEach(function (ref) {
            const li = createEl("li", "advisor-ref-row");
            li.appendChild(createEl("span", "advisor-ref-title", ref.title || "Reference"));
            const safeUrl = sanitizeHttpUrl(ref.source_url);
            if (safeUrl) {
                li.appendChild(document.createTextNode(" "));
                const link = createEl("a", "advisor-ref-link", "Source");
                link.href = safeUrl;
                link.target = "_blank";
                link.rel = "noopener noreferrer";
                li.appendChild(link);
            }
            list.appendChild(li);
        });
        section.appendChild(list);
        bodyEl.appendChild(section);
    }

    function renderGeneratedRecommendation(data) {
        const rec = data.recommendation;
        if (!rec) {
            return;
        }
        const badgeText = data.cache_hit
            ? "Previously generated (cached" +
              (data.generated_at ? ": " + formatDisplayTimestamp(data.generated_at) : "") +
              ")"
            : "Generated" +
              (data.generated_at ? ": " + formatDisplayTimestamp(data.generated_at) : "");

        const bodyEl = renderPanelShell({
            cacheBadgeText: badgeText,
            liveAnnouncement: "AI water utilization and treatment recommendations loaded.",
        });
        if (!bodyEl) {
            return;
        }

        renderCategorySection(bodyEl, rec);
        renderViolationTableSection(bodyEl, rec);
        renderRecommendationsSection(bodyEl, rec);
        renderSupportingReferencesSection(bodyEl, rec);
    }

    function renderFallbackRecommendation(data) {
        const rec = data.recommendation;
        const bodyEl = renderPanelShell({
            liveAnnouncement:
                "AI recommendations could not be generated. Showing verified model and standards information.",
        });
        if (!bodyEl) {
            return;
        }

        const banner = createEl("div", "advisor-banner advisor-banner-warning");
        banner.setAttribute("role", "alert");
        banner.appendChild(
            createEl(
                "strong",
                "",
                "AI recommendations unavailable: "
            )
        );
        banner.appendChild(
            document.createTextNode(
                data.message ||
                    "Showing verified model classification and assessed parameter exceedances."
            )
        );
        bodyEl.appendChild(banner);

        bodyEl.appendChild(
            buildGenerateActionControls(
                "Click to retry generating AI recommendations.",
                "Retry AI Recommendations"
            )
        );

        if (rec) {
            renderCategorySection(bodyEl, rec);
            renderViolationTableSection(bodyEl, rec);
            bodyEl.appendChild(
                createEl("p", "advisor-compliance-note", getComplianceNoticeText(rec))
            );
            renderSupportingReferencesSection(bodyEl, rec);
        }
    }

    function renderInitialOrStatusPrompt(statusType, customMessage) {
        let instruction =
            "Click Generate AI Recommendations to view parameter exceedances and concise treatment or utilization steps for this sample.";
        let bannerEl = null;

        if (statusType === "stale_cache") {
            bannerEl = createEl(
                "div",
                "advisor-banner advisor-banner-warning",
                "The previously cached recommendation is outdated because sample measurements, predictions, or reference rules changed. Generate a fresh recommendation below."
            );
        } else if (statusType === "cache_revalidation_required") {
            bannerEl = createEl(
                "div",
                "advisor-banner advisor-banner-info",
                "This sample does not have a finalized database prediction yet. Click Generate AI Recommendations to evaluate it and produce current advice."
            );
        } else if (statusType === "stale_input") {
            bannerEl = createEl(
                "div",
                "advisor-banner advisor-banner-warning",
                customMessage ||
                    "Sample data changed during generation. Outdated output was discarded; click Generate AI Recommendations to run again."
            );
        } else if (statusType === "error") {
            bannerEl = createEl(
                "div",
                "advisor-banner advisor-banner-danger",
                customMessage ||
                    "Unable to check or generate recommendations right now."
            );
        }

        const bodyEl = renderPanelShell({
            liveAnnouncement: bannerEl ? bannerEl.textContent : undefined,
        });
        if (!bodyEl) {
            return;
        }

        if (bannerEl) {
            bannerEl.setAttribute("role", statusType === "error" ? "alert" : "status");
            bodyEl.appendChild(bannerEl);
        }

        if (statusType !== "resource_version_mismatch") {
            bodyEl.appendChild(buildGenerateActionControls(instruction));
        }
    }

    function performReadOnlyCacheLookup(sampleId) {
        abortActiveRequest();
        const reqToken = ++state.requestToken;
        const controller = new AbortController();
        state.abortController = controller;

        renderInitialOrStatusPrompt("recommendation_not_generated");

        fetch("/api/samples/" + encodeURIComponent(sampleId) + "/recommendations", {
            method: "GET",
            signal: controller.signal,
        })
            .then(function (response) {
                return response
                    .json()
                    .catch(function () {
                        return null;
                    })
                    .then(function (data) {
                        return { ok: response.ok, status: response.status, data: data };
                    });
            })
            .then(function (result) {
                if (
                    reqToken !== state.requestToken ||
                    Number(sampleId) !== Number(state.selectedSampleId)
                ) {
                    return;
                }
                const payload = result.data;
                if (
                    payload &&
                    payload.sample_id !== undefined &&
                    Number(payload.sample_id) !== Number(state.selectedSampleId)
                ) {
                    return;
                }

                if (!result.ok || !payload) {
                    if (payload && payload.status === "resource_version_mismatch") {
                        renderInitialOrStatusPrompt(
                            "error",
                            "Service model or reference configurations were updated on disk. Please restart/reload the backend service before requesting recommendations."
                        );
                        return;
                    }
                    renderInitialOrStatusPrompt(
                        "error",
                        "Unable to check recommendation cache status right now. You may try generating a recommendation directly."
                    );
                    return;
                }

                if (payload.status === "generated" && payload.recommendation) {
                    renderGeneratedRecommendation(payload);
                } else if (payload.status === "stale_cache") {
                    renderInitialOrStatusPrompt("stale_cache");
                } else if (payload.status === "cache_revalidation_required") {
                    renderInitialOrStatusPrompt("cache_revalidation_required");
                } else {
                    renderInitialOrStatusPrompt("recommendation_not_generated");
                }
            })
            .catch(function (err) {
                if (err && err.name === "AbortError") {
                    return;
                }
                if (
                    reqToken !== state.requestToken ||
                    Number(sampleId) !== Number(state.selectedSampleId)
                ) {
                    return;
                }
                renderInitialOrStatusPrompt(
                    "error",
                    "Network error while checking recommendation status."
                );
            });
    }

    function triggerRecommendationGeneration(sampleId) {
        if (state.isGenerating || Number(sampleId) !== Number(state.selectedSampleId)) {
            return;
        }
        abortActiveRequest();
        const reqToken = ++state.requestToken;
        const controller = new AbortController();
        state.abortController = controller;
        state.isGenerating = true;

        renderLoadingState();

        fetch("/api/samples/" + encodeURIComponent(sampleId) + "/recommendations", {
            method: "POST",
            signal: controller.signal,
        })
            .then(function (response) {
                return response
                    .json()
                    .catch(function () {
                        return null;
                    })
                    .then(function (data) {
                        return { ok: response.ok, httpStatus: response.status, data: data };
                    });
            })
            .then(function (result) {
                if (
                    reqToken !== state.requestToken ||
                    Number(sampleId) !== Number(state.selectedSampleId)
                ) {
                    return;
                }
                state.isGenerating = false;
                state.abortController = null;

                const payload = result.data;
                if (
                    payload &&
                    payload.sample_id !== undefined &&
                    Number(payload.sample_id) !== Number(state.selectedSampleId)
                ) {
                    return;
                }

                if (payload && payload.status === "generated" && payload.recommendation) {
                    renderGeneratedRecommendation(payload);
                    return;
                }

                if (payload && payload.status === "recommendation_unavailable") {
                    renderFallbackRecommendation(payload);
                    return;
                }

                if (result.httpStatus === 409 && payload && payload.status === "stale_input") {
                    renderInitialOrStatusPrompt(
                        "stale_input",
                        payload.message ||
                            "Sample measurements changed while recommendations were being generated. Please generate again."
                    );
                    return;
                }

                if (
                    payload &&
                    payload.status === "resource_version_mismatch"
                ) {
                    renderInitialOrStatusPrompt(
                        "error",
                        "Model or knowledge-base resources changed on disk. Service restart is required before recommendations can be cached."
                    );
                    return;
                }

                renderInitialOrStatusPrompt(
                    "error",
                    "Recommendation service is temporarily unavailable. Please try again shortly."
                );
            })
            .catch(function (err) {
                if (err && err.name === "AbortError") {
                    return;
                }
                if (
                    reqToken !== state.requestToken ||
                    Number(sampleId) !== Number(state.selectedSampleId)
                ) {
                    return;
                }
                state.isGenerating = false;
                state.abortController = null;
                renderInitialOrStatusPrompt(
                    "error",
                    "Network connection failed while requesting AI recommendations. Please try again."
                );
            });
    }

    function selectIndividualSample(sampleId, sampleDate) {
        state.selectedSampleId = Number(sampleId);
        state.selectedSampleDate = sampleDate || null;
        performReadOnlyCacheLookup(state.selectedSampleId);
    }

    function handleMonthlyPredictionSelection(monthlyData) {
        clearSelection();
        if (!monthlyData || typeof monthlyData !== "object") {
            return;
        }

        state.selectedWaterBody = monthlyData.water_body_name || null;
        state.selectedSource = monthlyData.source || null;
        state.selectedYear = monthlyData.year || null;
        state.selectedMonthLabel = monthlyData.month_label || null;
        state.candidateSamples = Array.isArray(monthlyData.candidate_samples)
            ? monthlyData.candidate_samples
            : [];

        if (monthlyData.sample_selection_ambiguous) {
            renderAmbiguousSamplePicker(monthlyData);
            return;
        }

        if (
            monthlyData.selected_sample_id !== null &&
            monthlyData.selected_sample_id !== undefined
        ) {
            const matched = state.candidateSamples.find(function (c) {
                return Number(c.sample_id) === Number(monthlyData.selected_sample_id);
            });
            selectIndividualSample(
                Number(monthlyData.selected_sample_id),
                matched ? matched.sample_date : null
            );
        }
    }

    window.HydrophilicAdvisor = {
        clearSelection: clearSelection,
        handleMonthlyPredictionSelection: handleMonthlyPredictionSelection,
        selectIndividualSample: selectIndividualSample,
    };
})();
