/* In-memory float32 MNIST kNN on 32-bit Arm with NEON/VFPv4. */
.syntax unified
.arch armv7-a
.fpu neon-vfpv4
.arm
.text
.balign 4
#include "knn5_labels.inc"

/* void knn5_mnist_expand_f32(const uint8_t *src, uint32_t count,
 *     const float pixel_table[256], float *dst);
 * The benchmark uses this outside the fit timer to stream directly into RAM.
 */
.global knn5_mnist_expand_f32
.type knn5_mnist_expand_f32, %function
knn5_mnist_expand_f32:
    cmp     r1, #0
    bxeq    lr
.Lexpand_pixel:
    ldrb    r12, [r0], #1
    ldr     r12, [r2, r12, lsl #2]
    str     r12, [r3], #4
    subs    r1, r1, #1
    bne     .Lexpand_pixel
    bx      lr
.size knn5_mnist_expand_f32, .-knn5_mnist_expand_f32

@ Squared norm of a 784-float image. r0 carries the pointer and result bits.
.Lnorm_f32:
    veor    q0, q0, q0
    veor    q1, q1, q1
    veor    q10, q10, q10
    veor    q11, q11, q11
    mov     r1, #7
.Lnorm_f32_pixels:
    @ Seven groups of sixteen pixels per loop, seven loops per image.
    .rept 7
    vld1.32 {d4-d7}, [r0]!
    vfma.f32 q0, q2, q2
    vfma.f32 q1, q3, q3
    vld1.32 {d4-d7}, [r0]!
    vfma.f32 q10, q2, q2
    vfma.f32 q11, q3, q3
    .endr
    subs    r1, r1, #1
    bne     .Lnorm_f32_pixels
    vadd.f32 q0, q0, q1
    vadd.f32 q10, q10, q11
    vadd.f32 q0, q0, q10
    vpadd.f32 d0, d0, d1
    vpadd.f32 d0, d0, d0
    vmov.32 r0, d0[0]
    bx      lr

/* The fitted model holds four 32-bit fields, in this order:
 *   const float *images, const uint8_t *labels,
 *   const float *squared_norms, uint32_t n_train.
 * int knn5_mnist_fit_f32(struct model *out, const float *images,
 *     const uint8_t *labels, uint32_t n_train, float squared_norms[n_train]);
 * Images are contiguous rows of 784 floats. The fitted model borrows the
 * images, labels, and norms. Keep them alive and unchanged while in use.
 * Returns -1 for too few rows, invalid labels, or nonfinite squared norms.
 * The output model is published only on success. Supply a fresh norms
 * buffer for each fit, since a failed fit can partially fill that buffer.
 */
.global knn5_mnist_fit_f32
.type knn5_mnist_fit_f32, %function
knn5_mnist_fit_f32:
    cmp     r3, #5
    blo     .Linvalid_size
    ldr     r12, [sp]              @ Caller-owned norms buffer
    push    {r4-r11, r12, lr}
    mov     r4, r0                 @ Output model
    mov     r5, r1                 @ Original image pointer
    mov     r6, r2                 @ Original label pointer
    mov     r7, r3                 @ Number of images
    mov     r8, r12                @ Original norms pointer

    mov     r0, r6
    mov     r1, r7
    check_digit_labels .Linvalid_data

    mov     r9, r5                 @ Current image pointer
    mov     r10, r7                @ Rows remaining
    mov     r11, r8                @ Current norm pointer
    movw    r12, #0
    movt    r12, #0x7f80           @ Positive infinity in IEEE 754 binary32
.Lfit_f32_rows:
    mov     r0, r9
    bl      .Lnorm_f32
    cmp     r0, r12                @ Norms are nonnegative; reject Inf and NaN
    bhs     .Linvalid_data
    str     r0, [r11], #4
    add     r9, r9, #3136          @ 784 floats per row
    subs    r10, r10, #1
    bne     .Lfit_f32_rows

    str     r5, [r4]
    str     r6, [r4, #4]
    str     r8, [r4, #8]
    str     r7, [r4, #12]
    mov     r0, #0
    pop     {r4-r11, r12, pc}
.Linvalid_data:
    mvn     r0, #0
    pop     {r4-r11, r12, pc}
.Linvalid_size:
    mvn     r0, #0
    bx      lr
.size knn5_mnist_fit_f32, .-knn5_mnist_fit_f32

@ Squared differences for sixteen floats. Preserve the original per-lane FMA order.
.macro float_dist16 train, query
    vld1.32 {d4-d7}, [\train]!
    vld1.32 {d16-d19}, [\query]!
    vsub.f32 q8, q2, q8
    vsub.f32 q9, q3, q9
    vfma.f32 q0, q8, q8
    vfma.f32 q1, q9, q9
    vld1.32 {d4-d7}, [\train]!
    vld1.32 {d16-d19}, [\query]!
    vsub.f32 q8, q2, q8
    vsub.f32 q9, q3, q9
    vfma.f32 q10, q8, q8
    vfma.f32 q11, q9, q9
.endm

.macro clear_float_accumulators
    veor    q0, q0, q0
    veor    q1, q1, q1
    veor    q10, q10, q10
    veor    q11, q11, q11
.endm

.macro reject_float_bound
    vadd.f32 q12, q0, q1
    vadd.f32 q13, q10, q11
    vadd.f32 q12, q12, q13
    vpadd.f32 d24, d24, d25
    vpadd.f32 d24, d24, d24
    vmov.32 r7, d24[0]
    ldr     r2, [r11, #16]
    cmp     r7, r2
    bhs     .Lreject_f32_row
.endm

/* Update one query's top five for a contiguous slice of training rows.
 * r0=train, r1=row count, r2=query, r3=indices, [sp]=squared distances,
 * [sp+4]=global index of the first training row.
 */
.Lupdate_neighbors_f32:
    push    {r4-r11, r12, lr}
    mov     r4, r0
    mov     r5, r2
    mov     r9, r3
    ldr     r11, [sp, #40]
    ldr     r6, [sp, #44]
    add     r10, r6, r1
.Lscan_f32:
    /* Check 192 center pixels, then extend to the right. Omitted squares
     * are nonnegative and the remaining terms keep their accumulation order.
     */
    clear_float_accumulators
    add     r0, r4, #(288 * 4)
    add     r8, r5, #(288 * 4)
    .rept 12
    float_dist16 r0, r8
    .endr
    reject_float_bound
    .rept 9
    float_dist16 r0, r8
    .endr
    reject_float_bound

    @ Recompute survivors in the original full-distance summation order.
    clear_float_accumulators
    mov     r8, r5
    mov     r12, #7
.Ldistance_f32_pixels:
    .rept 7
    float_dist16 r4, r8
    .endr
    subs    r12, r12, #1
    bne     .Ldistance_f32_pixels
    vadd.f32 q0, q0, q1
    vadd.f32 q10, q10, q11
    vadd.f32 q0, q0, q10
    vpadd.f32 d0, d0, d1
    vpadd.f32 d0, d0, d0
    vmov.32 r7, d0[0]

    @ Nonnegative finite IEEE 754 values sort by their unsigned bit patterns.
    @ Keep the earlier training index for equal distances.
    ldr     r0, [r11, #16]
    cmp     r7, r0
    bhs     .Lnext_f32_row
    mov     r12, #16
.Linsert_f32:
    cmp     r12, #0
    beq     .Lstore_f32
    sub     r2, r12, #4
    ldr     r0, [r11, r2]
    cmp     r7, r0
    bhs     .Lstore_f32
    ldr     r1, [r9, r2]
    str     r0, [r11, r12]
    str     r1, [r9, r12]
    mov     r12, r2
    b       .Linsert_f32
.Lstore_f32:
    str     r7, [r11, r12]
    str     r6, [r9, r12]
.Lnext_f32_row:
    add     r6, r6, #1
    cmp     r6, r10
    blo     .Lscan_f32
    pop     {r4-r11, r12, pc}
.Lreject_f32_row:
    add     r4, r4, #3136
    b       .Lnext_f32_row

#ifndef KNN5_F32_BLOCK_ROWS
#define KNN5_F32_BLOCK_ROWS 128
#endif

/* int knn5_mnist_neighbors_f32(const struct model *model,
 *     const float *queries, uint32_t n_queries,
 *     uint32_t *indices, float *squared_distances);
 * Each output is n_queries by 5, in distance then training-index order.
 * Uses direct squared differences for float32 accuracy. Returns -1 for an
 * unfitted model, nonfinite query norm, or fewer than five finite distances.
 */
.global knn5_mnist_neighbors_f32
.type knn5_mnist_neighbors_f32, %function
knn5_mnist_neighbors_f32:
    ldr     r12, [r0, #12]
    cmp     r12, #5
    blo     .Linvalid_size
    cmp     r2, #0
    moveq   r0, #0
    bxeq    lr
    push    {r4-r11, r12, lr}
    mov     r8, r3                  @ Output indices
    ldr     r9, [sp, #40]           @ Output squared distances
    sub     sp, sp, #16
    ldr     r4, [r0]                @ Current training block
    mov     r5, r12                 @ Training rows remaining
    mov     r6, r1                  @ Base query pointer
    mov     r7, r2                  @ Query count

    mov     r10, r7
    mov     r11, r6
    mov     r2, r8
    mov     r3, r9
    movw    r12, #0
    movt    r12, #0x7f80
.Linitialize_query_f32:
    mov     r0, r11
    bl      .Lnorm_f32
    cmp     r0, r12
    bhs     .Lneighbors_invalid_f32
    mvn     r0, #0
    .rept 5
    str     r0, [r2], #4
    str     r12, [r3], #4
    .endr
    add     r11, r11, #3136
    subs    r10, r10, #1
    bne     .Linitialize_query_f32

    mov     r10, #0                 @ Global index of this block's first row
.Lnext_training_block_f32:
    cmp     r5, #KNN5_F32_BLOCK_ROWS
    movhi   r11, #KNN5_F32_BLOCK_ROWS
    movls   r11, r5
    mov     r12, #0
.Lquery_in_block_f32:
    str     r12, [sp, #8]
    add     r3, r12, r12, lsl #2    @ Five output slots per query
    add     r2, r9, r3, lsl #2
    str     r2, [sp]
    str     r10, [sp, #4]
    mov     r2, #3136
    mla     r2, r12, r2, r6
    add     r3, r8, r3, lsl #2
    mov     r0, r4
    mov     r1, r11
    bl      .Lupdate_neighbors_f32
    ldr     r12, [sp, #8]
    add     r12, r12, #1
    cmp     r12, r7
    blo     .Lquery_in_block_f32
    mov     r12, #3136
    mla     r4, r11, r12, r4
    add     r10, r10, r11
    subs    r5, r5, r11
    bne     .Lnext_training_block_f32

    movw    r12, #0
    movt    r12, #0x7f80
    add     r9, r9, #16
.Lcheck_finite_neighbors_f32:
    ldr     r0, [r9], #20
    cmp     r0, r12
    bhs     .Lneighbors_invalid_f32
    subs    r7, r7, #1
    bne     .Lcheck_finite_neighbors_f32
    mov     r0, #0
    b       .Lneighbors_return_f32
.Lneighbors_invalid_f32:
    mvn     r0, #0
.Lneighbors_return_f32:
    add     sp, sp, #16
    pop     {r4-r11, r12, pc}
.size knn5_mnist_neighbors_f32, .-knn5_mnist_neighbors_f32

/* int knn5_mnist_predict_f32(const struct model *model,
 *     const float *queries, uint32_t n_queries, uint8_t *predictions);
 * Votes are uniform, and ties choose the lower digit label. Process at most
 * 64 queries per batch to keep native workspace bounded.
 */
.global knn5_mnist_predict_f32
.type knn5_mnist_predict_f32, %function
knn5_mnist_predict_f32:
    ldr     r12, [r0, #12]
    cmp     r12, #5
    blo     .Linvalid_size
    cmp     r2, #0
    moveq   r0, #0
    bxeq    lr
    push    {r4-r11, r12, lr}
    mov     r4, r0
    mov     r5, r1
    mov     r6, r2
    mov     r7, r3
    ldr     r8, [r0, #4]
    sub     sp, sp, #2560           @ Two 64-by-5 arrays of 32-bit values
    sub     sp, sp, #24             @ Outgoing argument and ten vote counters
.Lpredict_batch_f32:
    cmp     r6, #64
    movhi   r9, #64
    movls   r9, r6
    add     r10, sp, #24
    add     r11, r10, #1280
    str     r11, [sp]
    mov     r0, r4
    mov     r1, r5
    mov     r2, r9
    mov     r3, r10
    bl      knn5_mnist_neighbors_f32
    cmp     r0, #0
    bne     .Lpredict_return_f32
    sub     r6, r6, r9
    mov     r12, #3136
    mla     r5, r9, r12, r5
.Lvote_query_f32:
    add     r3, sp, #8
    mov     r0, #0
    str     r0, [r3]
    str     r0, [r3, #4]
    str     r0, [r3, #8]
    mov     r12, #5
.Lvote_neighbor_f32:
    ldr     r0, [r10], #4
    ldrb    r1, [r8, r0]
    cmp     r1, #9
    bhi     .Lvote_invalid_f32
    ldrb    r2, [r3, r1]
    add     r2, r2, #1
    strb    r2, [r3, r1]
    subs    r12, r12, #1
    bne     .Lvote_neighbor_f32
    mov     r0, #0
    mov     r1, #0
    mov     r2, #0
.Lbest_vote_f32:
    ldrb    r12, [r3, r2]
    cmp     r12, r1
    movhi   r0, r2
    movhi   r1, r12
    add     r2, r2, #1
    cmp     r2, #10
    blo     .Lbest_vote_f32
    strb    r0, [r7], #1
    subs    r9, r9, #1
    bne     .Lvote_query_f32
    cmp     r6, #0
    bne     .Lpredict_batch_f32
    mov     r0, #0
    b       .Lpredict_return_f32
.Lvote_invalid_f32:
    mvn     r0, #0
.Lpredict_return_f32:
    add     sp, sp, #24
    add     sp, sp, #2560
    pop     {r4-r11, r12, pc}
.size knn5_mnist_predict_f32, .-knn5_mnist_predict_f32

.section .note.GNU-stack,"",%progbits
