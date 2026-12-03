# Lab 3: Market Basket Analysis with the Apriori Algorithm

Finding which products customers buy together, and ranking those patterns so they can guide shelf layout, bundles and promotions.

**Task:** unsupervised learning (association rule mining) · **Stack:** Python, pandas, mlxtend, Matplotlib, Google Colab

---

## What was done

I applied the Apriori algorithm to 315 retail transactions to find frequent itemsets and association rules of the form *X → Y* ("customers who buy X also tend to buy Y"). The raw receipts were turned into a one-hot transaction table, several support thresholds were compared, and the rules were scored with support, confidence and lift.

## Dataset

| Property | Value |
|---|---|
| Transactions | 315 baskets (one row each), 1 to 7 items per basket, about 4 on average |
| Items | 9: Bagel, Bread, Cheese, Diaper, Eggs, Meat, Milk, Pencil, Wine |
| Format | Excel sheet with seven item "slots" per row; unused slots left blank |

## Methodology

1. **Preprocessing.** Turned each row into a list of items, dropped blank (NaN) cells and stripped whitespace so the same item is never counted under two names.
2. **Encoding.** Used `TransactionEncoder` to build a 315 × 9 True/False table, the format `apriori()` needs.
3. **Frequent itemsets.** Apriori grows itemsets one size at a time and prunes any candidate with an infrequent subset (the Apriori property).
4. **Threshold selection.** Swept minimum support with confidence fixed at 0.5:

   | Min. support | Frequent itemsets | Rules (conf ≥ 0.5) | Rules with lift > 1 |
   |---|---|---|---|
   | 0.05 | 209 | 433 | 430 |
   | **0.10** | **100** | **166** | **164** |
   | 0.15 | 54 | 62 | 61 |
   | 0.20 | 33 | 35 | 34 |

   I chose **0.10**. At 0.05 some rules rested on only 16 transactions, and at 0.20 mostly simple pairs remained. At 0.10, every itemset appears in at least 32 baskets.
5. **Rule generation and ranking.** Kept rules with confidence ≥ 0.5, removed rules with lift ≤ 1 (no positive link), and ranked by lift, using confidence to break ties.

**Metrics:** Support = P(X ∪ Y) · Confidence = P(Y | X) · Lift = Confidence / Support(Y), where lift > 1 means a positive association.

## Results

- **100 frequent itemsets** (9 singles, 36 pairs, 51 triples, 4 quadruples) and **164 positive rules** (lift 1.009 to 2.089).
- 20 rules met the stricter target of lift > 1.5 and confidence > 0.6.

| # | Antecedent (X) | Consequent (Y) | Support | Confidence | Lift |
|---|---|---|---|---|---|
| 1 | Meat, Milk | Cheese, Eggs | 0.152 | 0.623 | **2.089** |
| 2 | Cheese, Eggs | Meat, Milk | 0.152 | 0.511 | 2.089 |
| 3 | Eggs, Milk | Cheese, Meat | 0.152 | 0.623 | 1.925 |
| 6 | Cheese, Meat, Milk | Eggs | 0.152 | 0.750 | 1.712 |
| 7 | Eggs, Meat, Milk | Cheese | 0.152 | **0.857** | 1.709 |
| 8 | Eggs, Pencil | Wine | 0.121 | 0.731 | 1.668 |
| 10 | Meat, Milk | Cheese | 0.203 | 0.831 | 1.657 |

*(Full top-20 table is produced by the notebook.)*

**Key findings**

- **A clear grocery bundle.** Cheese, Meat, Milk and Eggs appear in 17 of the top 20 rules. Customers who buy meat and milk are about **2× as likely** as average to also buy cheese and eggs. A shop could place these items together or promote them as a bundle.
- **Lift vs confidence.** Rules 1 and 2 use the same items in opposite directions, so they share lift (2.089) but differ in confidence (0.623 vs 0.511). Lift measures how strongly the items are linked, while confidence shows which direction is more reliable for recommendations.
- **High support does not mean strong.** The most common rules, such as {Meat} → {Cheese} (support 0.324), have only moderate lift (1.36). The strongest associations sit around support 0.15, so ranking by support alone would hide them.
- **Correlation is not causation.** Rules that link Wine with Pencil or Diaper are statistically strong but make little shopping sense. Patterns like these need domain checking before they drive decisions.

<p align="center">
  <img src="images/top20_rules_by_lift.png" width="560" alt="Top 20 rules by lift"><br>
  <em>Lift of the top 20 rules. The dashed line marks lift = 1 (independent items).</em>
</p>

<p align="center">
  <img src="images/support_vs_confidence.png" width="460" alt="Support vs confidence coloured by lift">
  <img src="images/item_support.png" width="400" alt="Item support"><br>
  <em>Left: all 164 rules, support vs confidence, coloured by lift. Right: support of each item.</em>
</p>

## What I learned

- **Unsupervised pattern mining.** The task has no target label, so the algorithm has to find structure by itself, and judging the result depends on well-chosen metrics.
- **Why lift matters.** Bread appears in about half of all baskets, so any rule ending in Bread looks reliable by confidence alone. Lift corrects for how popular an item already is.
- **Thresholds shape the answer.** Sweeping minimum support showed the trade-off between finding many rules and finding rules that can be trusted.
- **Turning output into decisions.** Rules became concrete retail actions: product placement, bundles and cross-selling.
- **Healthy scepticism.** A strong rule in a small dataset can be an artefact of how the data were collected, so it needs a sanity check.

## Limitations and next steps

- Small dataset with only nine items. Quantities, prices and purchase time are ignored. Some rules appear twice in opposite directions.
- Next steps: apply the method to a larger real-world dataset, compare with FP-Growth, add measures such as conviction, and remove mirrored rules.

## How to run

```bash
pip install -r requirements.txt
# put Market_Apriori.xlsx in data/ (see data/README.md)
jupyter notebook market_basket_apriori.ipynb
```
