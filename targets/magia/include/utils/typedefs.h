/**
 * @file
 * @brief Common scalar type definitions (half-precision float).
 */
#ifndef TYPEDEFS_H_
#define TYPEDEFS_H_

/**
 * @brief IEEE-754 half-precision floating-point type.
 *
 * GCC_MULTILIB doesn't know what a float16 is.
 */
typedef _Float16 float16;

#endif /* TYPEDEFS_H_ */
