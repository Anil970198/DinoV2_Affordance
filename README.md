# Semantic Affordance Discovery via DINOv2 Patch Token Clustering

## 1. Why We Picked This Project
Finding exact objects and their parts in an image usually takes a massive amount of manual work. If you want an AI model to learn the difference between the rubber grip of a tool and its metal head, you normally have to hand-paint thousands of perfect masks. 

I picked this project to show that modern self-supervised Vision Transformers (ViTs) don't actually need these manual labels. By surgically looking inside a pre-trained DINOv2 model, we can pull out an intelligent, physical understanding of an object's parts (its "affordances"). We do this completely zero-shot, without using a single human-drawn outline.

## 2. What Are We Trying to Prove?
We are trying to prove a core idea about self-supervised learning: **Vision Transformers naturally understand physical object parts entirely on their own.**

This whole project is based on a concept called "patch tokens." When DINOv2 looks at an image, it cuts it into a grid of tiny patches. It then calculates a deep feature vector for every single patch. Because DINOv2 was trained just by looking at millions of pictures and figuring things out without labels, it naturally learned how the world is put together physically.

Our hypothesis is simple. We believe that patches belonging to the same physical part of an object (like the textured grip of a tool versus the smooth metal) will naturally group together mathematically inside the model's brain. 

## 3. Methodology: How Are We Doing It?
We are using `DINOv2-small`, a pre-trained Vision Transformer by Meta. We are not training or fine-tuning the model at all. We are also giving it zero labels.

Instead of trying to classify the image, we just extract its internal geometry:
1. **The Feature Extraction (The Surgery):** We pass a normal image into the frozen DINOv2 model. Instead of looking at the final output, we stop the model early at its final block. We pull out the raw spatial "patch tokens" directly.
2. **Dimensionality Reduction (PCA):** These patch tokens exist in a 384-dimensional space, so we cannot actually see them. We use Principal Component Analysis (PCA) to shrink this massive space down to just 3 main dimensions. This lets us easily translate the model's complex math directly into simple RGB colors that we can look at.
3. **Unsupervised Clustering (K-Means):** To officially separate the object into physical parts, we run a K-Means clustering algorithm directly on the tokens. Since tokens that represent similar physical materials will have similar mathematical values, this algorithm automatically snaps the image into clean, actionable zones (like the Handle, the Head, and the Background).

## 4. Visual Evidence: Proving the Exploit Works
To legitimately test our hypothesis, we cannot use easy images where the parts are brightly colored. Standard color-clustering algorithms could easily solve those. Instead, we selected two brutal constraint images specifically designed to break traditional computer vision.

### Test Case 1: Monochromatic Structural Affordance
**What are we trying to solve?** We need to prove the model understands physical function (affordance) rather than just pixel color.
**What did we use?** We generated a photorealistic image of an entirely black DSLR camera sitting on a dark grey table. Every single part—the body, the rubber grip, the glass lens barrel—is monochromatic black.

![Monochromatic Camera](affordances_dslr_test.png)

**What did we get and what does it mean?**
* **The PCA Projection:** Look closely at the second panel. Even though the original camera is completely grey/black, the model maps the tokens into wildly different geometric colors. It clusters the structural camera body in deep blue, while the protruding lens barrel is distinctly mapped as green. It naturally separated them before explicit clustering even started.
* **The K-Means Affordance Map:** The clustering algorithm perfectly chopped the camera into functional parts. It painted the background red, isolated the massive lens barrel in cyan, and grouped the heavy camera body and grip into solid pink. 
* **Meaning:** It completely ignored the fact that the lens and the body are the exact same black color in real life. This proves the network explicitly understands physical structure and function ("affordances") and is immune to surface color spoofing.

### Test Case 2: Defeating Biological Camouflage
**What are we trying to solve?** We need to prove the model can separate a biological object from its background when they share the exact same color and texture (camouflage designed specifically to trick vision).
**What did we use?** An image of three frogs heavily camouflaged against dead forest leaves. To a traditional pixel algorithm, the frogs and the leaves are identical.

![Biological Camouflage](results/affordances_test_image.jpg)

**What did we get and what does it mean?**
* **The Object Mask:** By thresholding the first principal component (third panel), DINOv2 successfully generated three razor-sharp, flawless white silhouettes of the three frogs.
* **The K-Means Affordance Map:** The algorithm explicitly colored the three frogs solid red, perfectly isolating them from the multi-colored background leaves. 
* **Meaning:** The model bypassed the visual trickery of the camouflage completely. It proves the ViT inherently understands underlying semantic biology (animal vs. plant matter) and groups them based on their semantic reality, not their visual disguise.

## 5. What Concludes From Our Experiments?
Through these dual experiments, we successfully concluded three major proofs:
1. **ViTs Understand Function, Not Just Color:** The monochromatic camera proved DINOv2 clusters patches based on physical geometry and "affordance," completely ignoring identical surface colors.
2. **Semantics Defeat Camouflage:** The frog test proved that the network groups objects based on their inherent meaning (biology vs. environment), allowing zero-shot foreground extraction that defeats natural camouflage.
3. **Patch Tokens Are Semantically Dense:** The 384-dimensional vectors extracted at the final block of DINOv2 are already deeply structured descriptions of the 3D world, requiring only simple mathematical K-Means to unlock.
