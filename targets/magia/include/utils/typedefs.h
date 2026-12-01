/**
 * @file
 * @brief Common scalar type definitions (half-precision float).
 */
#ifndef TYPEDEFS_H_
#define TYPEDEFS_H_

// GCC_MULTILIB doesn't know what a float16 is.
#if CV32E40P == 1 || CV32E40X == 1
/**
 * @brief IEEE-754 half-precision floating-point type.
 *
 * Only defined when building for CV32E40P or CV32E40X (GCC_MULTILIB doesn't know what a
 * float16 is).
 */
typedef _Float16 float16;
#endif

#endif /* TYPEDEFS_H_ */
