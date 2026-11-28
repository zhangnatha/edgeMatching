#ifndef SHAPESEARCH_TEMPLATEMATCH_API_H
#define SHAPESEARCH_TEMPLATEMATCH_API_H

#include <stdint.h>
#include <stddef.h>

#if defined(_WIN32) && !defined(TM_STATIC)
# if defined(TM_BUILDING_LIBRARY)
#  define TM_API __declspec(dllexport)
# else
#  define TM_API __declspec(dllimport)
# endif
#else
# if defined(__GNUC__) && __GNUC__ >= 4
#  define TM_API __attribute__((visibility("default")))
# else
#  define TM_API
# endif
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct tm_model tm_model;
typedef struct tm_results tm_results;

enum {
    TM_OK = 0,
    TM_INVALID_ARGUMENT = -1,
    TM_ERROR = -2,
    TM_BUFFER_TOO_SMALL = -3
};

/* 边缘提取方法 (对应 T_T::EdgeMethod) */
enum {
    TM_EDGE_CURRENT = 0,     /* Canny + 抛物线亚像素 */
    TM_EDGE_DEVERNAY = 1,    /* Devernay 亚像素算法 */
    TM_EDGE_CANNY_PIXEL = 2  /* Canny 像素级边缘 */
};

/* 模板原点模式 (对应 T_T::TemplateOriginMode) */
enum {
    TM_ORIGIN_IMAGE_CENTER = 0,
    TM_ORIGIN_DOMAIN_CENTROID = 1
};

/* 梯度极性度量方式 (对应 I_I::Metric) */
enum {
    TM_METRIC_USE_POLARITY = 0,
    TM_METRIC_IGNORE_LOCAL_POLARITY = 1,
    TM_METRIC_IGNORE_GLOBAL_POLARITY = 2
};

typedef struct tm_image {
    const uint8_t* pixels; /* 灰度单通道图像 (1ch) 或多通道图像 (channels > 1) */
    int width, height;
    size_t stride_bytes;
} tm_image;

typedef struct tm_create_options {
    uint32_t struct_size;
    int template_id;       /* 模板正整数 ID，默认 1 */
    int pyramid_levels;    /* -1 = 自动，0..7 = 固定金字塔顶层 */
    float angle_start;     /* 起始搜索角度 (度)，默认 -180 */
    float angle_end;       /* 终止搜索角度 (度，闭区间)，默认 180 */
    float angle_step;      /* 角度步长 (度)，默认 1.0 */
    int create_otsu;       /* 0: 手动对比度阈值，1: Otsu 自动阈值 */
    float contrast_low;    /* 边缘低阈值 [0..255]，默认 25 */
    float contrast_high;   /* 边缘高阈值 [0..255]，默认 100 */
    int edge_method;       /* 边缘提取算法：TM_EDGE_CURRENT / TM_EDGE_DEVERNAY / TM_EDGE_CANNY_PIXEL */
    int origin_mode;       /* 原点模式：TM_ORIGIN_IMAGE_CENTER / TM_ORIGIN_DOMAIN_CENTROID */
} tm_create_options;

typedef struct tm_find_options {
    uint32_t struct_size;
    float angle_start;       /* 起始搜索角度 (度)，默认 -180 */
    float angle_end;         /* 终止搜索角度 (度，闭区间)，默认 180 */
    float min_score;         /* 最低匹配得分 [0..1]，默认 0.70 */
    int max_matches;         /* 最大匹配目标数 >= 1，默认 200 */
    float max_overlap;       /* 最大重叠率 [0..1]，默认 0.50 */
    int find_levels;         /* 金字塔层数：-1 = 自动 (使用模型层数)，0..7 = 固定层数 */
    float greediness;        /* 贪婪度 [0..1]，默认 0.90 */
    int sort_by_y;           /* 0 = 按得分降序，1 = 按 Y 坐标排序 */
    float scale_min;         /* 最小缩放比例 > 0，默认 1.0 */
    float scale_max;         /* 最大缩放比例 >= scale_min，默认 1.0 */
    float scale_step;        /* 缩放步长 > 0，默认 1.0 (多尺度如 0.05) */
    float min_visible_ratio; /* 最小可见比例 [0..1]，默认 1.0 (1.0 = 完全在场景内，<1 = 允许边界裁剪) */
    int min_contrast;        /* 最小对比度 [0..255]，默认 0 */
    int metric;              /* 极性度量：TM_METRIC_USE_POLARITY / IGNORE_LOCAL / IGNORE_GLOBAL */
    int subpixel_mode;       /* 亚像素模式：0 = 关闭，1 = 亚像素姿态精细化 */
    int use_simd;            /* 硬件加速：0 = 标量计算，1 = 启用 AVX2 SIMD */
    int roi_enabled;         /* 0 = 全图搜索，1 = 限制在 roi_[xywh] 区域搜索 */
    int roi_x, roi_y, roi_w, roi_h;
} tm_find_options;

typedef struct tm_point { float x, y; } tm_point;
typedef struct tm_detail { float x, y, dx, dy, score; } tm_detail;
typedef struct tm_feature { float x, y, dx, dy; } tm_feature;

typedef struct tm_match {
    float x, y, angle_deg;
    float scale_x, scale_y;
    float score;
    int template_id;
    float visible_ratio;
    float matched_ratio;
} tm_match;

TM_API const char* tm_version(void);
TM_API const char* tm_last_error(void);
TM_API int tm_simd_available(void);

TM_API void tm_create_options_default(tm_create_options* options);
TM_API void tm_find_options_default(tm_find_options* options);
TM_API int tm_auto_create_options(const tm_image* image, tm_create_options* options, int* updated);

TM_API size_t tm_model_level_count(const tm_model* model);
TM_API int tm_model_features(const tm_model* model, int level, tm_feature* features,
                             size_t capacity, size_t* required, int* width, int* height);
TM_API int tm_model_get_options(const tm_model* model, tm_create_options* options);

TM_API int tm_model_create(const tm_image* image, const tm_image* mask,
                           const tm_create_options* options, tm_model** result);
TM_API int tm_model_read(const char* path, tm_model** result);
TM_API int tm_model_write(const tm_model* model, const char* path);
TM_API int tm_model_draw_pyramid(const tm_model* model, const tm_image* template_image, const char* output_png_path);
TM_API void tm_model_free(tm_model* model);

TM_API int tm_find(const tm_model* model, const tm_image* scene,
                   const tm_find_options* options, tm_results** result);
TM_API int tm_find_masked(const tm_model* model, const tm_image* scene, const tm_image* scene_mask,
                          const tm_find_options* options, tm_results** result);
TM_API int tm_find_models(const tm_model* const* models, size_t model_count,
                          const tm_image* scene, const tm_image* scene_mask,
                          const tm_find_options* options, tm_results** result);

TM_API size_t tm_results_count(const tm_results* results);
TM_API int tm_results_get(const tm_results* results, size_t index, tm_match* match);
TM_API int tm_results_model_index(const tm_results* results, size_t index, int* model_index);
TM_API int tm_results_details(const tm_results* results, size_t index,
                              tm_detail* points, size_t capacity, size_t* required);
TM_API int tm_results_contour(const tm_results* results, size_t index,
                              tm_point* points, size_t capacity, size_t* required);
TM_API int tm_results_bounding_box(const tm_results* results, size_t index,
                                   tm_point* points, size_t capacity, size_t* required);
TM_API void tm_results_free(tm_results* results);

#ifdef __cplusplus
}
#endif

#endif /* SHAPESEARCH_TEMPLATEMATCH_API_H */
