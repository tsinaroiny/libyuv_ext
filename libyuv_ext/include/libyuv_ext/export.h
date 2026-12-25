#ifndef LIBYUV_EXT_EXPORT_H_
#define LIBYUV_EXT_EXPORT_H_

#if !defined(LYE_API)
#if defined(_WIN32) || defined(__CYGWIN__)
#if defined(LYE_BUILDING_SHARED_LIBRARY)
#define LYE_API __declspec(dllexport)
#elif defined(LYE_USING_SHARED_LIBRARY)
#define LYE_API __declspec(dllimport)
#else
#define LYE_API
#endif
#elif defined(__GNUC__) && (__GNUC__ >= 4) && \
    (defined(LYE_BUILDING_SHARED_LIBRARY) ||  \
     defined(LYE_USING_SHARED_LIBRARY))
#define LYE_API __attribute__((visibility("default")))
#else
#define LYE_API
#endif
#endif

#endif  // LIBYUV_EXT_EXPORT_H_
