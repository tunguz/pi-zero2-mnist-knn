/* Validate r1 digit labels starting at r0. Only caller-saved registers
 * and NEON vectors are clobbered. Fall through on success.
 */
.macro check_digit_labels invalid
    veor    q0, q0, q0
    veor    q1, q1, q1
    veor    q2, q2, q2
    veor    q3, q3, q3
    cmp     r1, #64
    blo     .Llabels_reduce_groups\@
.Llabels_group\@:
    vld1.8  {d16-d19}, [r0]!
    vmax.u8 q0, q0, q8
    vmax.u8 q1, q1, q9
    vld1.8  {d16-d19}, [r0]!
    vmax.u8 q2, q2, q8
    vmax.u8 q3, q3, q9
    sub     r1, r1, #64
    cmp     r1, #64
    bhs     .Llabels_group\@
.Llabels_reduce_groups\@:
    vmax.u8 q0, q0, q1
    vmax.u8 q2, q2, q3
    vmax.u8 q0, q0, q2
    cmp     r1, #16
    blo     .Llabels_reduce\@
.Llabels_vector\@:
    vld1.8  {d2-d3}, [r0]!
    vmax.u8 q0, q0, q1
    sub     r1, r1, #16
    cmp     r1, #16
    bhs     .Llabels_vector\@
.Llabels_reduce\@:
    vmax.u8 d0, d0, d1
    vpmax.u8 d0, d0, d0
    vpmax.u8 d0, d0, d0
    vpmax.u8 d0, d0, d0
    vmov.u8 r2, d0[0]
    cmp     r2, #9
    bhi     \invalid
    cmp     r1, #0
    beq     .Llabels_done\@
.Llabels_byte\@:
    ldrb    r2, [r0], #1
    cmp     r2, #9
    bhi     \invalid
    subs    r1, r1, #1
    bne     .Llabels_byte\@
.Llabels_done\@:
.endm
