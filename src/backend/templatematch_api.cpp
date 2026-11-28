#include "backend/templatematch.h"
#include "algorithm/Type.h"
#include "algorithm/MakeTemplateV1.h"
#include "algorithm/FindTemplateV1.h"
#include "algorithm/ModelIdNormalization.h"
#include "algorithm/ROI.h"

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

struct tm_model {
    T_T::Template::Ptr ptr;
    tm_create_options options{};
    int width = 0;
    int height = 0;
    int level_count = 1;
    std::vector<std::vector<tm_feature>> layer_features;
    std::vector<int> layer_widths;
    std::vector<int> layer_heights;
    /* 相对于模型原点的规范特征外接矩形角点 */
    std::vector<tm_point> canonical_bbox;
};

struct tm_results {
    std::vector<tm_match> matches;
    std::vector<int> model_indices;
    std::vector<std::vector<tm_point>> contours;
    std::vector<std::vector<tm_point>> bounding_boxes;
    std::vector<std::vector<tm_detail>> details;
};

namespace {
thread_local std::string last_error;

template <class F>
int checked(F fn) {
    try {
        fn();
        return TM_OK;
    } catch (const std::invalid_argument& e) {
        last_error = e.what();
        return TM_INVALID_ARGUMENT;
    } catch (const std::exception& e) {
        last_error = e.what();
        return TM_ERROR;
    } catch (...) {
        last_error = "Unknown template matching error";
        return TM_ERROR;
    }
}

void require(bool condition, const char* message) {
    if (!condition) throw std::invalid_argument(message);
}

cv::Mat wrapGrayImage(const tm_image* src) {
    if (!src || !src->pixels || src->width <= 0 || src->height <= 0) return cv::Mat();
    size_t step = src->stride_bytes >= size_t(src->width) ? src->stride_bytes : size_t(src->width);
    cv::Mat borrowed(src->height, src->width, CV_8UC1, const_cast<uint8_t*>(src->pixels), step);
    return borrowed.clone();
}

bool endsWithIgnoreCase(const std::string& text, const std::string& suffix) {
    if (text.size() < suffix.size()) return false;
    const size_t offset = text.size() - suffix.size();
    for (size_t i = 0; i < suffix.size(); ++i) {
        if (std::tolower(static_cast<unsigned char>(text[offset + i])) !=
            std::tolower(static_cast<unsigned char>(suffix[i]))) {
            return false;
        }
    }
    return true;
}

bool isBinaryModelPath(const std::string& path) {
    return endsWithIgnoreCase(path, ".bin") || endsWithIgnoreCase(path, ".shm");
}

void expandModelAngles(const T_T::Template::Ptr& tpl) {
    if (!tpl) return;
    const int layerCount = std::min(std::max(1, tpl->template_cfg.num_levels + 1),
                                    static_cast<int>(tpl->templates.size()));
    for (int index = 0; index < layerCount; ++index) {
        auto& layer = tpl->templates[index];
        if (!layer || layer->shape_angle.empty() || !layer->shape_angle[0]) continue;
        const int shapeSize = static_cast<int>(layer->shape_angle[0]->shape_point.size());
        if (shapeSize == 0) continue;

        if (layer->shape_angle.size() <= 1) {
            const int aStart = tpl->template_cfg.angle_start;
            const int aStop = tpl->template_cfg.angle_end;
            const double aStep = (index == 0) ? tpl->template_cfg.angle_step : static_cast<double>(index * 2);
            const double eps = std::max(1e-9, std::abs(aStep) * 1e-9);
            auto appendAngle = [&](double ang) {
                for (const auto& ex : layer->shape_angle) {
                    if (ex && std::abs(ex->angle - ang) <= eps) return;
                }
                auto item = std::make_shared<T_T::ShapeAngle>();
                item->angle = ang;
                layer->shape_angle.push_back(item);
            };
            if (aStart == aStop) {
                appendAngle(static_cast<double>(aStart));
            } else if (aStep > 0.0) {
                const double span = static_cast<double>(aStop) - aStart;
                const int cnt = std::max(0, static_cast<int>(std::floor(span / aStep + eps)));
                for (int k = 0; k < cnt; ++k) {
                    const double ang = aStart + static_cast<double>(k) * aStep;
                    if (ang < aStop - eps) appendAngle(ang);
                }
                if (layer->shape_angle.empty() || std::abs(layer->shape_angle.back()->angle - aStop) > eps) {
                    appendAngle(static_cast<double>(aStop));
                }
            }
        }

        const int angleNum = static_cast<int>(layer->shape_angle.size());
        for (int i = 1; i < angleNum; ++i) {
            layer->shape_angle[i]->shape_point.resize(shapeSize);
        }
#pragma omp parallel for
        for (int i = 1; i < angleNum; ++i) {
            const double angle = -layer->shape_angle[i]->angle;
            const double rad = angle * M_PI / 180.0;
            const double c = std::cos(rad);
            const double s = std::sin(rad);
            const auto& basePts = layer->shape_angle[0]->shape_point;
            auto& dstPts = layer->shape_angle[i]->shape_point;
            for (int j = 0; j < shapeSize; ++j) {
                const double X0 = basePts[j].x;
                const double Y0 = -basePts[j].y;
                const double X = X0 * c - Y0 * s;
                const double Y = X0 * s + Y0 * c;
                dstPts[j].x = X;
                dstPts[j].y = -Y;

                const float DX0 = basePts[j].edge_dx;
                const float DY0 = -basePts[j].edge_dy;
                dstPts[j].edge_dx = static_cast<float>(DX0 * c - DY0 * s);
                dstPts[j].edge_dy = static_cast<float>(-(DX0 * s + DY0 * c));
            }
        }

        for (const auto& sa : layer->shape_angle) {
            if (!sa || sa->shape_point.empty()) continue;
            int minX = static_cast<int>(std::floor(sa->shape_point[0].x));
            int maxX = static_cast<int>(std::ceil(sa->shape_point[0].x));
            int minY = static_cast<int>(std::floor(sa->shape_point[0].y));
            int maxY = static_cast<int>(std::ceil(sa->shape_point[0].y));
            for (const auto& pt : sa->shape_point) {
                minX = std::min(minX, static_cast<int>(std::floor(pt.x)));
                maxX = std::max(maxX, static_cast<int>(std::ceil(pt.x)));
                minY = std::min(minY, static_cast<int>(std::floor(pt.y)));
                maxY = std::max(maxY, static_cast<int>(std::ceil(pt.y)));
            }
            sa->bbx = {minX, minY, maxX, maxY};
        }
    }
}

void populateModelCache(tm_model* mdl) {
    if (!mdl || !mdl->ptr) return;
    const auto& cfg = mdl->ptr->template_cfg;
    mdl->width = std::max(1, cfg.image_width);
    mdl->height = std::max(1, cfg.image_height);

    const int configured = std::max(1, cfg.num_levels + 1);
    const int count = std::min(configured, static_cast<int>(mdl->ptr->templates.size()));
    mdl->level_count = std::max(1, count);
    mdl->layer_features.assign(mdl->level_count, {});
    mdl->layer_widths.assign(mdl->level_count, mdl->width);
    mdl->layer_heights.assign(mdl->level_count, mdl->height);

    int lw = mdl->width;
    int lh = mdl->height;
    for (int lv = 0; lv < mdl->level_count; ++lv) {
        if (lv > 0) {
            lw = std::max(1, lw / 2);
            lh = std::max(1, lh / 2);
        }
        mdl->layer_widths[lv] = lw;
        mdl->layer_heights[lv] = lh;

        if (lv >= static_cast<int>(mdl->ptr->templates.size()) ||
            !mdl->ptr->templates[lv] ||
            mdl->ptr->templates[lv]->shape_angle.empty() ||
            !mdl->ptr->templates[lv]->shape_angle[0]) {
            continue;
        }
        const auto& pts = mdl->ptr->templates[lv]->shape_angle[0]->shape_point;
        const double scale = static_cast<double>(1 << lv);
        const double ox = (cfg.origin_mode == T_T::ORIGIN_DOMAIN_CENTROID)
            ? (cfg.origin_x / scale)
            : (lw * 0.5);
        const double oy = (cfg.origin_mode == T_T::ORIGIN_DOMAIN_CENTROID)
            ? (cfg.origin_y / scale)
            : (lh * 0.5);

        auto& dst = mdl->layer_features[lv];
        dst.reserve(pts.size());
        for (const auto& sp : pts) {
            const float fx = static_cast<float>(ox + sp.x);
            const float fy = static_cast<float>(oy + sp.y);
            const float len = std::hypot(sp.edge_dx, sp.edge_dy);
            const float nx = len > 1e-6f ? (sp.edge_dx / len) : 1.0f;
            const float ny = len > 1e-6f ? (sp.edge_dy / len) : 0.0f;
            dst.push_back({fx, fy, nx, ny});
        }
    }

    mdl->canonical_bbox.clear();
    if (!mdl->ptr->templates.empty() && mdl->ptr->templates[0] &&
        !mdl->ptr->templates[0]->shape_angle.empty() &&
        mdl->ptr->templates[0]->shape_angle[0] &&
        !mdl->ptr->templates[0]->shape_angle[0]->shape_point.empty()) {
        const auto& pts = mdl->ptr->templates[0]->shape_angle[0]->shape_point;
        if (pts.size() >= 3) {
            std::vector<cv::Point2f> cv_pts;
            cv_pts.reserve(pts.size());
            for (const auto& sp : pts) {
                cv_pts.emplace_back(static_cast<float>(sp.x), static_cast<float>(sp.y));
            }
            cv::RotatedRect rrect = cv::minAreaRect(cv_pts);
            cv::Point2f box_pts[4];
            rrect.points(box_pts);
            mdl->canonical_bbox = {
                {box_pts[0].x, box_pts[0].y},
                {box_pts[1].x, box_pts[1].y},
                {box_pts[2].x, box_pts[2].y},
                {box_pts[3].x, box_pts[3].y}
            };
        } else {
            double minX = pts[0].x, maxX = pts[0].x;
            double minY = pts[0].y, maxY = pts[0].y;
            for (const auto& sp : pts) {
                minX = std::min(minX, sp.x);
                maxX = std::max(maxX, sp.x);
                minY = std::min(minY, sp.y);
                maxY = std::max(maxY, sp.y);
            }
            mdl->canonical_bbox = {
                {float(minX), float(minY)},
                {float(maxX), float(minY)},
                {float(maxX), float(maxY)},
                {float(minX), float(maxY)}
            };
        }
    }

    tm_create_options_default(&mdl->options);
    mdl->options.template_id = std::max(1, cfg.id);
    mdl->options.pyramid_levels = cfg.num_levels;
    mdl->options.angle_start = static_cast<float>(cfg.angle_start);
    mdl->options.angle_end = static_cast<float>(cfg.angle_end);
    mdl->options.angle_step = static_cast<float>(cfg.angle_step);
    mdl->options.create_otsu = cfg.create_otsu ? 1 : 0;
    mdl->options.contrast_low = static_cast<float>(cfg.min_contrast);
    mdl->options.contrast_high = static_cast<float>(cfg.max_contrast);
    mdl->options.edge_method = static_cast<int>(cfg.edge_method);
    mdl->options.origin_mode = static_cast<int>(cfg.origin_mode);
}

tm_point transformCanonical(float cx, float cy, const T_T::MatchResult& r) {
    const double rad = r.pose.angle * M_PI / 180.0;
    const double c = std::cos(rad);
    const double s = std::sin(rad);
    return {
        static_cast<float>(r.pose.x + r.scale * (cx * c + cy * s)),
        static_cast<float>(r.pose.y + r.scale * (-cx * s + cy * c))
    };
}

void buildResultsGeometry(const cv::Mat& sceneGray,
                          const std::vector<const tm_model*>& inputModels,
                          const std::vector<T_T::MatchResult>& rawResults,
                          int metric,
                          tm_results* out) {
    cv::Mat gx, gy;
    if (!sceneGray.empty()) {
        cv::Sobel(sceneGray, gx, CV_32F, 1, 0, 1);
        cv::Sobel(sceneGray, gy, CV_32F, 0, 1, 1);
        cv::Mat mag;
        cv::magnitude(gx, gy, mag);
        cv::Mat valid = mag > 1e-6f;
        cv::divide(gx, mag, gx, 1.0, CV_32F);
        cv::divide(gy, mag, gy, 1.0, CV_32F);
        gx.setTo(0.0f, ~valid);
        gy.setTo(0.0f, ~valid);
    }

    out->matches.reserve(rawResults.size());
    out->model_indices.reserve(rawResults.size());
    out->contours.reserve(rawResults.size());
    out->bounding_boxes.reserve(rawResults.size());
    out->details.reserve(rawResults.size());

    for (const auto& r : rawResults) {
        int mIdx = 0;
        const tm_model* matchedMdl = inputModels.empty() ? nullptr : inputModels[0];
        for (size_t k = 0; k < inputModels.size(); ++k) {
            if (inputModels[k] && inputModels[k]->ptr &&
                inputModels[k]->ptr->template_cfg.id == r.template_id) {
                mIdx = static_cast<int>(k);
                matchedMdl = inputModels[k];
                break;
            }
        }

        tm_match m{};
        m.x = static_cast<float>(r.pose.x);
        m.y = static_cast<float>(r.pose.y);
        m.angle_deg = static_cast<float>(r.pose.angle);
        m.scale_x = static_cast<float>(r.scale);
        m.scale_y = static_cast<float>(r.scale);
        m.score = static_cast<float>(r.score);
        m.template_id = r.template_id;
        m.visible_ratio = static_cast<float>(r.visible_ratio);
        m.matched_ratio = static_cast<float>(r.matched_ratio);
        out->matches.push_back(m);
        out->model_indices.push_back(mIdx);

        std::vector<tm_point> frameCorners;
        std::vector<tm_point> tightCorners;
        std::vector<tm_detail> dets;

        if (matchedMdl && matchedMdl->ptr) {
            const auto& cfg = matchedMdl->ptr->template_cfg;
            const double w = std::max(1, cfg.image_width);
            const double h = std::max(1, cfg.image_height);
            const double ox = (cfg.origin_mode == T_T::ORIGIN_DOMAIN_CENTROID) ? cfg.origin_x : w * 0.5;
            const double oy = (cfg.origin_mode == T_T::ORIGIN_DOMAIN_CENTROID) ? cfg.origin_y : h * 0.5;

            frameCorners = {
                transformCanonical(float(-ox), float(-oy), r),
                transformCanonical(float(w - ox), float(-oy), r),
                transformCanonical(float(w - ox), float(h - oy), r),
                transformCanonical(float(-ox), float(h - oy), r)
            };

            if (matchedMdl->canonical_bbox.size() == 4) {
                tightCorners.reserve(4);
                for (const auto& cb : matchedMdl->canonical_bbox) {
                    tightCorners.push_back(transformCanonical(cb.x, cb.y, r));
                }
            }

            if (!matchedMdl->ptr->templates.empty() && matchedMdl->ptr->templates[0] &&
                !matchedMdl->ptr->templates[0]->shape_angle.empty() &&
                matchedMdl->ptr->templates[0]->shape_angle[0]) {
                const auto& canonicalPts = matchedMdl->ptr->templates[0]->shape_angle[0]->shape_point;
                const double rad = r.pose.angle * M_PI / 180.0;
                const double c = std::cos(rad);
                const double s = std::sin(rad);

                dets.reserve(canonicalPts.size());
                double globalSum = 0.0;
                for (const auto& sp : canonicalPts) {
                    const float px = static_cast<float>(r.pose.x + r.scale * (sp.x * c + sp.y * s));
                    const float py = static_cast<float>(r.pose.y + r.scale * (-sp.x * s + sp.y * c));
                    const float len = std::hypot(sp.edge_dx, sp.edge_dy);
                    const float ux = len > 1e-6f ? (sp.edge_dx / len) : 1.0f;
                    const float uy = len > 1e-6f ? (sp.edge_dy / len) : 0.0f;
                    const float rdx = static_cast<float>(ux * c + uy * s);
                    const float rdy = static_cast<float>(-ux * s + uy * c);

                    float sim = 0.0f;
                    const int ix = cvRound(px), iy = cvRound(py);
                    if (!gx.empty() && ix >= 0 && iy >= 0 && ix < gx.cols && iy < gx.rows) {
                        sim = gx.at<float>(iy, ix) * rdx + gy.at<float>(iy, ix) * rdy;
                    }
                    sim = std::max(-1.0f, std::min(1.0f, sim));
                    globalSum += sim;
                    dets.push_back({px, py, rdx, rdy, sim});
                }
                const float globalPol = globalSum < 0.0 ? -1.0f : 1.0f;
                for (auto& d : dets) {
                    if (metric == TM_METRIC_IGNORE_LOCAL_POLARITY) d.score = std::abs(d.score);
                    else if (metric == TM_METRIC_IGNORE_GLOBAL_POLARITY) d.score *= globalPol;
                }
            }
        }

        out->contours.push_back(std::move(frameCorners));
        out->bounding_boxes.push_back(std::move(tightCorners));
        out->details.push_back(std::move(dets));
    }
}
} // namespace

extern "C" {

const char* tm_version(void) {
    return "1.0.0";
}

const char* tm_last_error(void) {
    return last_error.c_str();
}

int tm_simd_available(void) {
    return SM_V1::SearchTemplate::isSimdAvailable() ? 1 : 0;
}

void tm_create_options_default(tm_create_options* p) {
    if (!p) return;
    std::memset(p, 0, sizeof(*p));
    p->struct_size = sizeof(*p);
    p->template_id = 1;
    p->pyramid_levels = -1;
    p->angle_start = -180.0f;
    p->angle_end = 180.0f;
    p->angle_step = 1.0f;
    p->create_otsu = 0;
    p->contrast_low = 25.0f;
    p->contrast_high = 100.0f;
    p->edge_method = TM_EDGE_CURRENT;
    p->origin_mode = TM_ORIGIN_IMAGE_CENTER;
}

void tm_find_options_default(tm_find_options* p) {
    if (!p) return;
    std::memset(p, 0, sizeof(*p));
    p->struct_size = sizeof(*p);
    p->angle_start = -180.0f;
    p->angle_end = 180.0f;
    p->min_score = 0.70f;
    p->max_matches = 200;
    p->max_overlap = 0.50f;
    p->find_levels = -1;
    p->greediness = 0.90f;
    p->sort_by_y = 0;
    p->scale_min = 1.0f;
    p->scale_max = 1.0f;
    p->scale_step = 1.0f;
    p->min_visible_ratio = 1.0f;
    p->min_contrast = 0;
    p->metric = TM_METRIC_USE_POLARITY;
    p->subpixel_mode = 0;
    p->use_simd = SM_V1::SearchTemplate::isSimdAvailable() ? 1 : 0;
    p->roi_enabled = 0;
    p->roi_x = p->roi_y = p->roi_w = p->roi_h = 0;
}

int tm_auto_create_options(const tm_image* image, tm_create_options* options, int* updated) {
    if (updated) *updated = 0;
    return checked([&] {
        require(image && image->pixels && image->width > 0 && image->height > 0, "Invalid image");
        require(options && options->struct_size == sizeof(*options), "Invalid creation options");

        cv::Mat gray = wrapGrayImage(image);
        cv::Mat otsuOut;
        double high = cv::threshold(gray, otsuOut, 0, 255, cv::THRESH_BINARY | cv::THRESH_OTSU);
        high = std::max(16.0, std::min(220.0, high));
        double low = std::max(8.0, std::round(high * 0.4));
        options->contrast_high = static_cast<float>(std::round(high));
        options->contrast_low = static_cast<float>(low);
        options->pyramid_levels = -1;

        const double diag = std::hypot(double(image->width), double(image->height));
        if (diag > 10.0) {
            double step = (2.0 / diag) * (180.0 / M_PI);
            step = std::max(0.25, std::min(2.0, std::round(step * 100.0) / 100.0));
            options->angle_step = static_cast<float>(step);
        }
        if (updated) *updated = 1;
    });
}

size_t tm_model_level_count(const tm_model* model) {
    return model ? static_cast<size_t>(model->level_count) : 0;
}

int tm_model_features(const tm_model* model, int level, tm_feature* features,
                      size_t capacity, size_t* required, int* width, int* height) {
    if (required) *required = 0;
    if (!model || !required || level < 0 || level >= model->level_count) {
        last_error = "Invalid model feature query";
        return TM_INVALID_ARGUMENT;
    }
    if (width) *width = model->layer_widths[level];
    if (height) *height = model->layer_heights[level];
    const auto& src = model->layer_features[level];
    *required = src.size();
    if (!features && capacity == 0) return TM_OK;
    if (!features || capacity < src.size()) {
        last_error = "Feature buffer too small";
        return TM_BUFFER_TOO_SMALL;
    }
    if (!src.empty()) std::copy(src.begin(), src.end(), features);
    return TM_OK;
}

int tm_model_get_options(const tm_model* model, tm_create_options* options) {
    if (!model || !options) {
        last_error = "Invalid model or options pointer";
        return TM_INVALID_ARGUMENT;
    }
    *options = model->options;
    return TM_OK;
}

int tm_model_create(const tm_image* image, const tm_image* mask,
                    const tm_create_options* options, tm_model** result) {
    if (result) *result = nullptr;
    return checked([&] {
        require(image && image->pixels && image->width >= 5 && image->height >= 5,
                "Template image must be at least 5x5 pixels");
        require(options && options->struct_size == sizeof(*options) && result,
                "Invalid options or result pointer");
        require(options->template_id > 0, "Template ID must be positive");
        require(options->angle_end >= options->angle_start, "Angle end must be >= angle start");
        require(options->angle_step > 0.0f, "Angle step must be > 0");
        if (!options->create_otsu) {
            require(options->contrast_high >= options->contrast_low,
                    "High contrast must be >= low contrast");
        }

        cv::Mat tplMat = wrapGrayImage(image);
        cv::Mat maskMat;
        if (mask && mask->pixels && mask->width > 0 && mask->height > 0) {
            require(mask->width == image->width && mask->height == image->height,
                    "Mask dimensions must match template image");
            maskMat = wrapGrayImage(mask);
            cv::threshold(maskMat, maskMat, 127, 255, cv::THRESH_BINARY);
        } else {
            maskMat = cv::Mat(tplMat.rows, tplMat.cols, CV_8UC1, cv::Scalar(255));
        }

        SM_V1::CreateTemplate trainer;
        auto tplPtr = std::make_shared<T_T::Template>();
        tplPtr->template_cfg.id = options->template_id;

        const int levels = (options->pyramid_levels < -1) ? -1 : std::min(7, options->pyramid_levels);
        const int aStart = static_cast<int>(std::round(options->angle_start));
        const int aEnd = static_cast<int>(std::round(options->angle_end));
        const double aStep = static_cast<double>(options->angle_step);
        const bool otsu = options->create_otsu != 0;
        const int minCon = std::max(0, std::min(255, static_cast<int>(std::round(options->contrast_low))));
        const int maxCon = std::max(0, std::min(255, static_cast<int>(std::round(options->contrast_high))));
        const auto edgeMethod = static_cast<T_T::EdgeMethod>(std::max(0, std::min(2, options->edge_method)));
        const auto originMode = static_cast<T_T::TemplateOriginMode>(options->origin_mode == 1 ? 1 : 0);

        const bool ok = trainer.createTemplate(
            tplMat, maskMat, levels, aStart, aEnd, aStep, otsu,
            minCon, maxCon, tplPtr, edgeMethod, originMode);
        if (!ok || !tplPtr || tplPtr->templates.empty()) {
            throw std::runtime_error("Failed to create template model (insufficient edge features)");
        }
        expandModelAngles(tplPtr);

        auto mdl = std::unique_ptr<tm_model>(new tm_model);
        mdl->ptr = tplPtr;
        populateModelCache(mdl.get());
        require(!mdl->layer_features.empty() && !mdl->layer_features[0].empty(),
                "Created template model contains 0 canonical features");
        *result = mdl.release();
    });
}

int tm_model_read(const char* path, tm_model** result) {
    if (result) *result = nullptr;
    return checked([&] {
        require(path && *path && result, "Invalid model file path");
        std::string p(path);
        SM_V1::SearchTemplate loader;
        T_T::Template::Ptr loaded;
        if (isBinaryModelPath(p)) {
            loaded = loader.loadModelFileFromBinary(p);
            if (!loaded) loaded = loader.loadModelFileFromJson(p);
        } else {
            loaded = loader.loadModelFileFromJson(p);
            if (!loaded) loaded = loader.loadModelFileFromBinary(p);
        }
        if (!loaded || loaded->templates.empty()) {
            throw std::runtime_error("Failed to load template model: " + p);
        }
        auto mdl = std::unique_ptr<tm_model>(new tm_model);
        mdl->ptr = loaded;
        populateModelCache(mdl.get());
        *result = mdl.release();
    });
}

int tm_model_write(const tm_model* model, const char* path) {
    return checked([&] {
        require(model && model->ptr && path && *path, "Invalid model or output path");
        std::string p(path);
        SM_V1::CreateTemplate saver;
        bool ok = isBinaryModelPath(p)
            ? saver.saveModelFile2Binary(model->ptr, p)
            : saver.saveModelFile2Json(model->ptr, p);
        if (!ok) throw std::runtime_error("Failed to write template model: " + p);
    });
}

int tm_model_draw_pyramid(const tm_model* model, const tm_image* template_image, const char* output_png_path) {
    return checked([&] {
        require(model && model->ptr && template_image && template_image->pixels && output_png_path && *output_png_path,
                "Invalid arguments for pyramid feature visualization");
        cv::Mat tplMat = wrapGrayImage(template_image);
        SM_V1::CreateTemplate trainer;
        cv::Mat vis;
        if (!trainer.drawPyramidFeatures(tplMat, model->ptr, vis) || vis.empty()) {
            throw std::runtime_error("drawPyramidFeatures failed");
        }
        if (!cv::imwrite(output_png_path, vis)) {
            throw std::runtime_error(std::string("Cannot write pyramid image: ") + output_png_path);
        }
    });
}

void tm_model_free(tm_model* model) {
    delete model;
}

int tm_find_models(const tm_model* const* models, size_t model_count,
                   const tm_image* scene, const tm_image* scene_mask,
                   const tm_find_options* options, tm_results** result) {
    if (result) *result = nullptr;
    return checked([&] {
        require(models && model_count > 0 && scene && scene->pixels &&
                scene->width > 0 && scene->height > 0 && options &&
                options->struct_size == sizeof(*options) && result,
                "Invalid matching arguments");
        require(options->angle_end >= options->angle_start, "Search angle_end must be >= angle_start");
        require(options->min_score >= 0.0f && options->min_score <= 1.0f, "min_score must be in [0, 1]");
        require(options->max_overlap >= 0.0f && options->max_overlap <= 1.0f, "max_overlap must be in [0, 1]");
        require(options->scale_min > 0.0f && options->scale_max >= options->scale_min && options->scale_step > 0.0f,
                "Invalid scale range or scale_step");

        std::vector<const tm_model*> validModels;
        std::vector<T_T::Template::Ptr> tplPtrs;
        validModels.reserve(model_count);
        tplPtrs.reserve(model_count);
        for (size_t i = 0; i < model_count; ++i) {
            require(models[i] && models[i]->ptr, "Null model handle in model array");
            validModels.push_back(models[i]);
            tplPtrs.push_back(models[i]->ptr);
        }

        std::vector<SM_V1::ModelIdAssignment> assignments;
        std::string normErr;
        if (!SM_V1::normalizeTemplateIds(tplPtrs, assignments, &normErr)) {
            throw std::runtime_error("Model ID normalization failed: " + normErr);
        }
        struct RestoreIds {
            std::vector<T_T::Template::Ptr>& tpls;
            const std::vector<SM_V1::ModelIdAssignment>& assign;
            ~RestoreIds() {
                for (size_t i = 0; i < tpls.size() && i < assign.size(); ++i) {
                    if (tpls[i]) tpls[i]->template_cfg.id = assign[i].original_id;
                }
            }
        } guard{tplPtrs, assignments};

        cv::Mat sceneMat = wrapGrayImage(scene);
        cv::Mat sMask;
        if (scene_mask && scene_mask->pixels && scene_mask->width == scene->width && scene_mask->height == scene->height) {
            sMask = wrapGrayImage(scene_mask);
        }

        T_T::ScaleSearchCfg scaleCfg(
            options->scale_min,
            options->scale_max,
            options->scale_step,
            std::max(0.0f, std::min(1.0f, options->min_visible_ratio)),
            options->subpixel_mode != 0,
            std::max(0, std::min(255, options->min_contrast)),
            std::max(0, std::min(2, options->metric)),
            options->use_simd != 0);

        ROI searchRoi;
        if (options->roi_enabled && options->roi_w > 0 && options->roi_h > 0) {
            searchRoi = ROI(cv::Rect(options->roi_x, options->roi_y, options->roi_w, options->roi_h));
        }

        const int aStart = static_cast<int>(std::round(options->angle_start));
        const int aEnd = static_cast<int>(std::round(options->angle_end));
        const int maxMatches = std::max(1, options->max_matches);
        const int levels = options->find_levels;
        const float greed = std::max(0.0f, std::min(1.0f, options->greediness));
        const bool sortY = options->sort_by_y != 0;

        SM_V1::SearchTemplate matcher;
        std::vector<T_T::MatchResult> raw;
        bool ok = false;
        if (tplPtrs.size() == 1) {
            if (searchRoi.empty()) {
                ok = matcher.searchTemplate(sceneMat, sMask, tplPtrs[0], aStart, aEnd,
                                            options->min_score, maxMatches, options->max_overlap,
                                            levels, greed, sortY, scaleCfg, raw);
            } else {
                ok = matcher.searchTemplate(sceneMat, sMask, searchRoi, tplPtrs[0], aStart, aEnd,
                                            options->min_score, maxMatches, options->max_overlap,
                                            levels, greed, sortY, scaleCfg, raw);
            }
            for (auto& r : raw) {
                if (r.template_id <= 0) r.template_id = tplPtrs[0]->template_cfg.id;
            }
        } else {
            if (searchRoi.empty()) {
                ok = matcher.searchTemplate(sceneMat, sMask, tplPtrs, aStart, aEnd,
                                            options->min_score, maxMatches, options->max_overlap,
                                            levels, greed, sortY, scaleCfg, raw);
            } else {
                ok = matcher.searchTemplate(sceneMat, sMask, searchRoi, tplPtrs, aStart, aEnd,
                                            options->min_score, maxMatches, options->max_overlap,
                                            levels, greed, sortY, scaleCfg, raw);
            }
        }

        if (!ok) {
            throw std::runtime_error("SearchTemplate::searchTemplate returned failure");
        }

        auto out = std::unique_ptr<tm_results>(new tm_results);
        buildResultsGeometry(sceneMat, validModels, raw, options->metric, out.get());
        *result = out.release();
    });
}

int tm_find_masked(const tm_model* model, const tm_image* scene, const tm_image* scene_mask,
                   const tm_find_options* options, tm_results** result) {
    if (!model) {
        last_error = "Null model handle";
        return TM_INVALID_ARGUMENT;
    }
    const tm_model* arr[1] = {model};
    return tm_find_models(arr, 1, scene, scene_mask, options, result);
}

int tm_find(const tm_model* model, const tm_image* scene,
            const tm_find_options* options, tm_results** result) {
    return tm_find_masked(model, scene, nullptr, options, result);
}

size_t tm_results_count(const tm_results* results) {
    return results ? results->matches.size() : 0;
}

int tm_results_get(const tm_results* results, size_t index, tm_match* match) {
    if (!results || !match || index >= results->matches.size()) {
        last_error = "Invalid results index";
        return TM_INVALID_ARGUMENT;
    }
    *match = results->matches[index];
    return TM_OK;
}

int tm_results_model_index(const tm_results* results, size_t index, int* model_index) {
    if (!results || !model_index || index >= results->model_indices.size()) {
        last_error = "Invalid results index";
        return TM_INVALID_ARGUMENT;
    }
    *model_index = results->model_indices[index];
    return TM_OK;
}

int tm_results_details(const tm_results* results, size_t index,
                       tm_detail* points, size_t capacity, size_t* required) {
    if (required) *required = 0;
    if (!results || !required || index >= results->details.size()) {
        last_error = "Invalid details query";
        return TM_INVALID_ARGUMENT;
    }
    const auto& d = results->details[index];
    *required = d.size();
    if (!points && capacity == 0) return TM_OK;
    if (!points || capacity < d.size()) {
        last_error = "Detail buffer too small";
        return TM_BUFFER_TOO_SMALL;
    }
    if (!d.empty()) std::copy(d.begin(), d.end(), points);
    return TM_OK;
}

int tm_results_contour(const tm_results* results, size_t index,
                       tm_point* points, size_t capacity, size_t* required) {
    if (required) *required = 0;
    if (!results || !required || index >= results->contours.size()) {
        last_error = "Invalid contour query";
        return TM_INVALID_ARGUMENT;
    }
    const auto& c = results->contours[index];
    *required = c.size();
    if (!points && capacity == 0) return TM_OK;
    if (!points || capacity < c.size()) {
        last_error = "Contour buffer too small";
        return TM_BUFFER_TOO_SMALL;
    }
    if (!c.empty()) std::copy(c.begin(), c.end(), points);
    return TM_OK;
}

int tm_results_bounding_box(const tm_results* results, size_t index,
                            tm_point* points, size_t capacity, size_t* required) {
    if (required) *required = 0;
    if (!results || !required || index >= results->bounding_boxes.size()) {
        last_error = "Invalid bounding box query";
        return TM_INVALID_ARGUMENT;
    }
    const auto& b = results->bounding_boxes[index];
    *required = b.size();
    if (!points && capacity == 0) return TM_OK;
    if (!points || capacity < b.size()) {
        last_error = "Bounding box buffer too small";
        return TM_BUFFER_TOO_SMALL;
    }
    if (!b.empty()) std::copy(b.begin(), b.end(), points);
    return TM_OK;
}

void tm_results_free(tm_results* results) {
    delete results;
}

} // C 导出接口结束
