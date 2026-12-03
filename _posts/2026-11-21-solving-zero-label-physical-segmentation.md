---
title: "Solving Zero Label Physical Segmentation"
layout: post
date: 2026-11-21 12:00
tag:
  - computer vision
  - information theory
  - first principles
category: blog
author: kennethho
hidden: false
description: "How a physics-first 2D-to-1D reduction, CIELAB superpixels, and Jensen-Shannon Divergence solved zero-label soil texture segmentation under glare and marker-line artefacts."
---

When you have little to no labelled training data, reaching for a deep neural network is usually the fastest way to build a system that doesn't work in production. Often, the highest leverage move is to avoid machine learning altogether and exploit the physics of the problem first.

At Yara Digital Farming, I worked on **SmartJar**, a smartphone based soil texture analysis prototype designed to help smallholder farmers estimate the **sand, silt, and clay** composition of their soil without laboratory equipment. Because we had no labelled dataset of soil jar segmentation masks, training a supervised CNN was off the table. Instead, solving the problem required stepping back, reasoning from the physics of the measurement, and combining classical computer vision with information theory.

---

## 1. First-Principles Reduction: Turning 2D Segmentation into 1D Physics

The classic "jar test" for soil texture relies on **Stokes' Law**: when soil is shaken with water in a straight-sided glass jar and left to settle, heavier particles sink first. Over time, the soil separates into three vertically stacked, density-ordered horizontal layers beneath a supernatant water column:

1. **Sand** (bottom layer: heaviest, settles within minutes)
2. **Silt** (middle layer: settles over hours)
3. **Clay** (top soil layer: finest, settles last)

Because the jar is a uniform cylinder, the relative volume fraction of each soil component reduces to its **vertical layer height**. Rather than running full 2D semantic segmentation over arbitrary shapes, the problem reduces to extracting a reliable 1D vertical profile of homogeneous colour texture bands inside the jar.

---

## 2. Where Standard Unsupervised Pipelines Break

Our initial zero label computer vision pipeline followed a standard classical computer vision sequence:

1. **Background Removal:** Isolate the foreground glass jar from cluttered farm and table backgrounds.
2. **Superpixel Over-Segmentation (SLIC in `LABxy` space):** Partition the jar image into perceptually uniform superpixels using CIELAB colour channels (`L*`, `a*`, `b*`) alongside spatial coordinates (`x`, `y`).
3. **Region Adjacency Graph (RAG) & Hierarchical Merging:** Connect neighbouring superpixels weighted by mean colour distance and merge adjacent regions iteratively.

In controlled illustrations, SLIC + RAG works cleanly. On real smartphone photos of glass jars, **three physical imaging artefacts broke the adjacency and mean colour assumptions**:

* **Specular Reflections:** Vertical glare streaks (from ambient light sources) across curved glass sliced a single continuous soil band into disconnected left and right segments.
* **External Jar Markings:** Measurement lines drawn on the outside of the jar physically bisected homogeneous soil layers, preventing standard RAG merging (which only merges *spatially adjacent* regions) from reuniting the split halves.
* **Lighting Gradients:** Uneven illumination across the curved jar creates shadows and bright spots across a single layer. This colour shift causes fixed colour thresholds to break one continuous soil layer into multiple false segments.

---

## 3. The Custom Fix: Distribution Based Merging (Jensen-Shannon Divergence) + Vertical Projection

To overcome specular reflections, marker lines, and lighting gradients without labelled training data, we augmented naive mean colour adjacency merging with a **colour distribution similarity and vertical proximity merge step**:

<figure class="post-figure">
  <img src="{{ site.url }}/assets/images/posts/smartjar-pipeline.svg" alt="SmartJar pipeline schematic showing a glare- and marker-split soil jar photo processed via SLIC LABxy superpixels, JSD plus vertical proximity non-adjacent merging, 1D y-axis modal projection, and USDA soil texture mapping" />
  <figcaption>Figure 1: End-to-end SmartJar zero label segmentation pipeline, reuniting non adjacent band fragments across glare and marker lines before collapsing to a 1D vertical profile.</figcaption>
</figure>

* **Colour Distribution Similarity (CIELAB + Jensen-Shannon Divergence):** Working in `CIELAB` separates specular glare (`L*` luminance) from underlying soil chrominance (`a*`, `b*`). Comparing full region colour distributions with **Jensen-Shannon Divergence (JSD)** (which is symmetric, bounded, and finite even when histogram bins have zero support in one region) avoids both the brittleness of mean colour thresholds and the singularities of raw KL divergence.
* **Non Adjacent Reunification via Vertical Proximity:** Two regions separated horizontally by a glare streak or a vertical mark still share almost identical vertical (`y`-axis) coordinates and colour distributions. By combining low JSD with vertical spatial proximity, the algorithm reunited fragmented bands across reflections and markings into coherent soil layers.
* **1D Modal Height Extraction & USDA Soil Texture Mapping:** Once regions were merged, we collapsed the 2D mask onto the vertical axis by taking the **modal (most frequent) segment label per horizontal row (`y` coordinate)**. This acted as a robust 1D filter against residual edge glare, yielding clean vertical pixel heights per stratum. Excluding the top water column and normalising the three soil band heights (`h_sand`, `h_silt`, `h_clay`) by total settled soil height converts directly into volume percentages on the ternary **USDA Soil Texture Triangle**. For example, in one illustrative prototype jar measuring `358 px` water (excluded), `190 px` clay, `280 px` silt, and `569 px` sand (`1,039 px` total soil), normalising yields **54.8% Sand, 26.9% Silt, and 18.3% Clay**, classifying the sample as **Sandy Loam**.

---

## 4. Scope, Limitations, and Lessons

Because this work was delivered as an **initial zero label algorithmic prototype** (with formal quantitative laboratory validation scoped for a later phase after my departure, and with patent filing initiated separately), performance during my tenure was evaluated visually across diverse smartphone samples rather than against a ground truth laboratory benchmark. The numerical example above is an illustrative single jar prototype output rather than a lab-validated accuracy metric.

Even as a prototype, SmartJar reinforced a principle that carries directly into modern AI engineering: **understand the physical and structural invariants of your domain before reaching for `model.fit()`**. When you exploit geometry (1D settling order) and information theory (JSD over colour distributions), you can solve real world measurement artefacts transparently, debug every failure mode visually, and build a strong baseline before collecting a single training label.
