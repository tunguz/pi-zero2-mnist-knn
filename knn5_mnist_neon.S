/* Exact 5-NN for 28 x 28 uint8 MNIST images on 32-bit Arm with NEON.
 * Squared-distance ties keep the lower training index. Vote ties choose
 * the lower label. Each image occupies 784 contiguous bytes.
 */
.syntax unified
.arch armv7-a
.fpu neon
.arm
.text
.balign 4
#include "knn5_labels.inc"

@ Process sixteen pixels into two vectors of uint32 dot-product sums.
.macro accumulate_dot a, b
    vld1.8  {d4-d5}, [r4]!
    vld1.8  {d6-d7}, [r8]!
    vmull.u8 q8, d4, d6
    vmull.u8 q9, d5, d7
    vpadal.u16 \a, q8
    vpadal.u16 \b, q9
.endm

.macro square_byte_group train, query, a, b
    vld1.8  {d4-d5}, [\train]!
    vld1.8  {d6-d7}, [\query]!
    vabd.u8 d4, d4, d6
    vabd.u8 d5, d5, d7
    vmull.u8 q8, d4, d4
    vmull.u8 q9, d5, d5
    vpadal.u16 \a, q8
    vpadal.u16 \b, q9
.endm

.macro clear_byte_accumulators
    veor    q0, q0, q0
    veor    q1, q1, q1
    veor    q10, q10, q10
    veor    q11, q11, q11
.endm

.macro reject_byte_bound
    vadd.i32 q12, q0, q1
    vadd.i32 q13, q10, q11
    vadd.i32 q12, q12, q13
    vpadd.i32 d24, d24, d25
    vpadd.i32 d24, d24, d24
    vmov.32 r7, d24[0]
    ldr     r2, [r11, #16]
    cmp     r7, r2
    bhs     .Lreject_image
.endm

@ Squared norm of one 784-byte image. r0 is the input pointer and result.
.Lsquared_norm:
    veor    q0, q0, q0
    veor    q1, q1, q1
    veor    q10, q10, q10
    veor    q11, q11, q11
    mov     r1, #6
.Lnorm_pixel_groups:
    pld     [r0, #512]
    pld     [r0, #576]
    @ Process 24 groups of 32 pixels, then handle the final sixteen.
    .rept 4
    vld1.8  {d4-d7}, [r0]!
    vmull.u8 q8, d4, d4
    vmull.u8 q9, d5, d5
    vmull.u8 q12, d6, d6
    vmull.u8 q13, d7, d7
    vpadal.u16 q0, q8
    vpadal.u16 q1, q9
    vpadal.u16 q10, q12
    vpadal.u16 q11, q13
    .endr
    subs    r1, r1, #1
    bne     .Lnorm_pixel_groups
    vld1.8  {d4-d5}, [r0]
    vmull.u8 q8, d4, d4
    vmull.u8 q9, d5, d5
    vpadal.u16 q0, q8
    vpadal.u16 q1, q9
    vadd.i32 q0, q0, q1
    vadd.i32 q10, q10, q11
    vadd.i32 q0, q0, q10
    vpadd.i32 d0, d0, d1
    vpadd.i32 d0, d0, d0
    vmov.32 r0, d0[0]
    bx      lr

/* A fitted model is four 32-bit fields in order:
 *   const uint8_t *images, const uint8_t *labels,
 *   const uint32_t *squared_norms, uint32_t n_train.
 * int knn5_mnist_fit(struct model *out, const uint8_t *train,
 *     const uint8_t *labels, uint32_t n_train, uint32_t *squared_norms);
 * Passing NULL for squared_norms fits a zero-copy model without preparation.
 * Otherwise it points to an aligned, writable buffer of n_train uint32s.
 * Keep the image, label, and any norm buffers alive and immutable in use.
 * Returns -1 for fewer than five rows or a label outside 0–9, publishing the
 * model and writing the norms only after all validation succeeds.
 */
.global knn5_mnist_fit
.type knn5_mnist_fit, %function
knn5_mnist_fit:
    cmp     r3, #5
    blo     .Ltoo_few_rows
    ldr     r12, [sp]              @ Aligned uint32 norm buffer
    push    {r4-r11, r12, lr}
    mov     r4, r0
    mov     r5, r1
    mov     r6, r2
    mov     r7, r3
    mov     r8, r12
    mov     r0, r6
    mov     r1, r7
    check_digit_labels .Lfit_invalid_label

    cmp     r8, #0
    beq     .Lpublish_fit
    mov     r0, r5
    mov     r1, r7
    mov     r2, r8
    bl      .Lfill_norms
.Lpublish_fit:
    str     r5, [r4]
    str     r6, [r4, #4]
    str     r8, [r4, #8]
    str     r7, [r4, #12]
    mov     r0, #0
    pop     {r4-r11, r12, pc}
.Lfit_invalid_label:
    mvn     r0, #0
    pop     {r4-r11, r12, pc}
.size knn5_mnist_fit, .-knn5_mnist_fit

/* int knn5_mnist_prepare(struct model *model, uint32_t *squared_norms);
 * Add a caller-owned norms buffer to an already fitted model. Existing
 * queries must finish before changing the model or its buffers.
 */
.global knn5_mnist_prepare
.type knn5_mnist_prepare, %function
knn5_mnist_prepare:
    cmp     r1, #0
    beq     .Ltoo_few_rows
    ldr     r12, [r0, #12]
    cmp     r12, #5
    blo     .Ltoo_few_rows
    push    {r4-r11, r12, lr}
    mov     r4, r0
    mov     r5, r1
    ldr     r0, [r4]
    mov     r1, r12
    mov     r2, r5
    bl      .Lfill_norms
    str     r5, [r4, #8]
    mov     r0, #0
    pop     {r4-r11, r12, pc}
.size knn5_mnist_prepare, .-knn5_mnist_prepare

@ Private helper. The calling entry points save r9-r11 for their callers.
.Lfill_norms:
    push    {r12, lr}
    mov     r9, r0
    mov     r10, r1
    mov     r11, r2
.Lfill_next_norm:
    mov     r0, r9
    bl      .Lsquared_norm
    str     r0, [r11], #4
    add     r9, r9, #784
    subs    r10, r10, #1
    bne     .Lfill_next_norm
    pop     {r12, pc}

/* int knn5_mnist_neighbors(const uint8_t *train, uint32_t n_train,
 *     const uint8_t *query, uint32_t indices[5], uint32_t distances[5]);
 * Outputs are sorted by distance then index. Returns -1 when n_train < 5.
 */
.global knn5_mnist_neighbors
.type knn5_mnist_neighbors, %function
knn5_mnist_neighbors:
    cmp     r1, #5
    blo     .Ltoo_few_rows
    push    {r4-r11, r12, lr}
    mov     r4, r0                  @ Current training pixel pointer
    mov     r5, r2                  @ Start of the query
    mov     r6, #0                  @ Current training index
    mov     r9, r3                  @ Neighbor indices
    mov     r10, r1                 @ Number of training images
    ldr     r11, [sp, #40]          @ Squared distances (fifth argument)
    sub     sp, sp, #8
    mov     r3, #0                  @ No precomputed norms on this entry point
    b       .Linitialize_neighbors
.size knn5_mnist_neighbors, .-knn5_mnist_neighbors

/* int knn5_mnist_neighbors_fitted(const struct model *model,
 *     const uint8_t *query, uint32_t indices[5], uint32_t distances[5]);
 */
.global knn5_mnist_neighbors_fitted
.type knn5_mnist_neighbors_fitted, %function
knn5_mnist_neighbors_fitted:
    ldr     r12, [r0, #12]
    cmp     r12, #5
    blo     .Ltoo_few_rows
    push    {r4-r11, r12, lr}
    sub     sp, sp, #8
    ldr     r4, [r0]
    mov     r5, r1
    mov     r6, #0
    mov     r9, r2
    mov     r10, r12
    mov     r11, r3
    ldr     r3, [r0, #8]           @ Cursor through the precomputed norms
    cmp     r3, #0
    beq     .Linitialize_neighbors
    mov     r0, r5
    bl      .Lsquared_norm         @ Only clobbers r0, r1 and caller-save vectors
    str     r0, [sp]               @ Query norm

.Linitialize_neighbors:
    mvn     r0, #0
    mov     r1, #16
.Linitialize:
    str     r0, [r9, r1]
    str     r0, [r11, r1]
    subs    r1, r1, #4
    bpl     .Linitialize

.Lscan_image:
    clear_byte_accumulators
    add     r0, r4, #288
    add     r8, r5, #288
    .rept 6
    square_byte_group r0, r8, q0, q1
    square_byte_group r0, r8, q10, q11
    .endr
    reject_byte_bound
    add     r0, r4, #224
    add     r8, r5, #224
    .rept 2
    square_byte_group r0, r8, q0, q1
    square_byte_group r0, r8, q10, q11
    .endr
    add     r0, r4, #480
    add     r8, r5, #480
    .rept 2
    square_byte_group r0, r8, q0, q1
    square_byte_group r0, r8, q10, q11
    .endr
    reject_byte_bound
    clear_byte_accumulators
    mov     r8, r5
    mov     r12, #7
    cmp     r3, #0
    bne     .Ldot_pixel_groups
.Lpixel_groups:
    @ Seven groups of sixteen pixels per loop, seven loops per image.
    .rept 7
    vld1.8  {d4-d5}, [r4]!
    vld1.8  {d6-d7}, [r8]!
    vabdl.u8 q8, d4, d6
    vabdl.u8 q9, d5, d7
    vmlal.u16 q0, d16, d16
    vmlal.u16 q1, d17, d17
    vmlal.u16 q10, d18, d18
    vmlal.u16 q11, d19, d19
    .endr
    subs    r12, r12, #1
    bne     .Lpixel_groups
    b       .Lreduce_distance

.Ldot_pixel_groups:
    .rept 3
    accumulate_dot q0, q1
    accumulate_dot q10, q11
    .endr
    accumulate_dot q0, q1
    subs    r12, r12, #1
    bne     .Ldot_pixel_groups

.Lreduce_distance:
    @ 784 * 255^2 = 50,979,600, so the sum fits in uint32.
    vadd.i32 q0, q0, q1
    vadd.i32 q10, q10, q11
    vadd.i32 q0, q0, q10
    vpadd.i32 d0, d0, d1
    vpadd.i32 d0, d0, d0
    vmov.32 r7, d0[0]

    @ Prepared path: squared distance = train norm + query norm - 2*dot.
    cmp     r3, #0
    beq     .Lrank_neighbor
    ldr     r0, [r3], #4
    ldr     r1, [sp]
    add     r0, r0, r1
    sub     r7, r0, r7, lsl #1

.Lrank_neighbor:
    ldr     r0, [r11, #16]
    cmp     r7, r0
    bhs     .Lnext_image
    mov     r12, #16
.Linsert_neighbor:
    cmp     r12, #0
    beq     .Lstore_neighbor
    sub     r2, r12, #4
    ldr     r0, [r11, r2]
    cmp     r7, r0
    bhs     .Lstore_neighbor
    ldr     r1, [r9, r2]
    str     r1, [r9, r12]
    str     r0, [r11, r12]
    mov     r12, r2
    b       .Linsert_neighbor
.Lstore_neighbor:
    str     r7, [r11, r12]
    str     r6, [r9, r12]
.Lnext_image:
    add     r6, r6, #1
    cmp     r6, r10
    blo     .Lscan_image
    mov     r0, #0
    add     sp, sp, #8
    pop     {r4-r11, r12, pc}
.Lreject_image:
    add     r4, r4, #784
    cmp     r3, #0
    addne   r3, r3, #4
    b       .Lnext_image
.Ltoo_few_rows:
    mvn     r0, #0
    bx      lr
.size knn5_mnist_neighbors_fitted, .-knn5_mnist_neighbors_fitted

.balign 4
/* int knn5_mnist_predict_small(const struct model *model,
 *     const uint8_t *queries, uint32_t n_queries, uint8_t *predictions);
 */
.global knn5_mnist_predict_small
.hidden knn5_mnist_predict_small
.type knn5_mnist_predict_small, %function
knn5_mnist_predict_small:
    ldr     r12, [r0, #12]
    cmp     r12, #5
    blo     .Ltoo_few_rows
    push    {r4-r11, r12, lr}
    mov     r4, r0
    ldr     r6, [r0, #4]
    mov     r7, r1
    mov     r8, r2
    mov     r9, r3
.Lpredict_setup:
    sub     sp, sp, #64
    add     r10, sp, #8             @ Five uint32 neighbor indices
    add     r11, sp, #48            @ Ten uint8 vote counts
    add     r12, sp, #28            @ Five uint32 squared distances
    str     r12, [sp]               @ Outgoing fifth argument
    cmp     r8, #0
    beq     .Lpredict_done

.Lpredict_image:
    mov     r0, r4
    mov     r1, r7
    mov     r2, r10
    add     r3, sp, #28
    bl      knn5_mnist_neighbors_fitted

.Lcount_votes:
    mov     r0, #0
    str     r0, [r11]
    str     r0, [r11, #4]
    str     r0, [r11, #8]
.Lvote:
    ldr     r1, [r10, r0, lsl #2]
    ldrb    r2, [r6, r1]
    cmp     r2, #9
    bhi     .Linvalid_label
    ldrb    r3, [r11, r2]
    add     r3, r3, #1
    strb    r3, [r11, r2]
    add     r0, r0, #1
    cmp     r0, #5
    blo     .Lvote

    mov     r0, #0                  @ Winning label
    mov     r1, #0                  @ Highest vote count
    mov     r2, #0                  @ Label under consideration
.Lbest_vote:
    ldrb    r3, [r11, r2]
    cmp     r3, r1
    movhi   r0, r2
    movhi   r1, r3
    add     r2, r2, #1
    cmp     r2, #10
    blo     .Lbest_vote
    strb    r0, [r9], #1
    add     r7, r7, #784
    subs    r8, r8, #1
    bne     .Lpredict_image

.Lpredict_done:
    mov     r0, #0
    b       .Lpredict_return
.Linvalid_label:
    mvn     r0, #0
.Lpredict_return:
    add     sp, sp, #64
    pop     {r4-r11, r12, pc}
.size knn5_mnist_predict_small, .-knn5_mnist_predict_small

/* Exact final score for a row from the projected candidate scan. */
.global knn5_u8_pair
.hidden knn5_u8_pair
.type knn5_u8_pair, %function
knn5_u8_pair:
    clear_byte_accumulators
    mov     r3, #7
    cmp     r2, #0
    bne     .Lpair_dot_loop
.Lpair_distance_loop:
    .rept 3
    square_byte_group r0, r1, q0, q1
    square_byte_group r0, r1, q10, q11
    .endr
    square_byte_group r0, r1, q0, q1
    subs    r3, r3, #1
    bne     .Lpair_distance_loop
    b       .Lpair_reduce
.Lpair_dot_loop:
    .rept 7
    vld1.8  {d4-d5}, [r0]!
    vld1.8  {d6-d7}, [r1]!
    vmull.u8 q8, d4, d6
    vmull.u8 q9, d5, d7
    vpadal.u16 q0, q8
    vpadal.u16 q1, q9
    .endr
    subs    r3, r3, #1
    bne     .Lpair_dot_loop
.Lpair_reduce:
    vadd.i32 q0, q0, q1
    vadd.i32 q10, q10, q11
    vadd.i32 q0, q0, q10
    vpadd.i32 d0, d0, d1
    vpadd.i32 d0, d0, d0
    vmov.32 r0, d0[0]
    bx      lr
.size knn5_u8_pair, .-knn5_u8_pair

.global knn5_u8_norm
.hidden knn5_u8_norm
.type knn5_u8_norm, %function
knn5_u8_norm:
    b       .Lsquared_norm
.size knn5_u8_norm, .-knn5_u8_norm

.section .note.GNU-stack,"",%progbits
