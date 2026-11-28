#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>
#include <opencv2/core.hpp>
#include "../backend/templatematch.h"

struct GLFWwindow;

struct ImageViewport {
    double zoom = 1.0, pan_x = 0.0, pan_y = 0.0;
    float canvas_width = 0.f, canvas_height = 0.f;
    bool fit_pending = true;
    void fit(int width, int height, double available_w, double available_h) {
        zoom = std::max(0.02, std::min(available_w / std::max(1, width), available_h / std::max(1, height)));
        zoom = std::min(zoom, 256.0);
        pan_x = (available_w - width * zoom) * 0.5;
        pan_y = (available_h - height * zoom) * 0.5;
        fit_pending = false;
    }
    double imageX(double screen_x) const { return (screen_x - pan_x) / zoom; }
    double imageY(double screen_y) const { return (screen_y - pan_y) / zoom; }
    void zoomAt(double requested, double mouse_x, double mouse_y) {
        const double x = imageX(mouse_x), y = imageY(mouse_y);
        zoom = std::max(0.02, std::min(256.0, requested));
        pan_x = mouse_x - x * zoom;
        pan_y = mouse_y - y * zoom;
    }
};

class Client {
public:
    struct ModelEntry {
        tm_model* handle = nullptr;
        std::string name;
        std::string source_path;
        cv::Mat template_image;
        cv::Mat mask_image;
        tm_create_options create_params{};
        size_t num_features = 0;
        int width = 0;
        int height = 0;
        bool enabled = true;
        bool model_from_template = true;
    };

    Client();
    ~Client();

    void selectPage(int page) { tab_request = page; }
    void draw();

    bool loadTemplateImage(const std::string& filepath);
    bool loadSourceImage(const std::string& filepath);
    bool loadMaskImage(const std::string& filepath);
    bool saveMaskImage(const std::string& filepath);
    void clearMask();
    void setRoiRect(int x, int y, int w, int h, float angle_deg = 0.f);
    bool saveRoiImageTo(const std::string& filepath);

    bool isShowTemplateFeatures() const { return show_template_features; }
    void setShowTemplateFeatures(bool s) { show_template_features = s; }
    bool isMaskEraseMode() const { return mask_erase_mode; }
    void setMaskEraseMode(bool e) { mask_erase_mode = e; }
    bool isMaskRestoreMode() const { return mask_restore_mode; }
    void setMaskRestoreMode(bool r) { mask_restore_mode = r; }
    int maskBrushRadius() const { return mask_brush_radius; }
    void setMaskBrushRadius(int r) { mask_brush_radius = r; }
    void paintMaskAt(int x, int y, int radius, bool restore = false);
    size_t activeFeatureCount() const;

    bool create(bool force_append = false);
    bool appendTemplate() { return create(true); }
    bool match();
    bool multiMatch();
    bool save(const std::string& image, const std::string& csv);

    void previewModel(int idx);
    bool addModelFromImage(const std::string& filepath);
    bool addModelFromFile(const std::string& filepath);
    void removeModelAt(int idx);
    void clearAllModels();

    bool loadSceneFolder(const std::string& dir_path, const std::string& initial_file = "");
    void prevSceneImage();
    void nextSceneImage();
    void selectSceneIndex(size_t idx);
    size_t sceneFolderCount() const { return scene_folder_files.size(); }
    size_t sceneFolderIndex() const { return scene_folder_index; }
    const std::vector<std::string>& sceneFolderFiles() const { return scene_folder_files; }

    size_t count() const { return rows.size(); }
    size_t featureCount() const { return features.size(); }
    size_t modelCount() const { return models.size(); }
    int activeModelIndex() const { return active_model_idx; }

    double create_ms = 0.0, match_ms = 0.0;
    cv::Mat rendered;
    bool is_english = false;
    int threads = 8;
    GLFWwindow* window = nullptr;
    const char* tr(const char* en, const char* zh) const { return is_english ? en : zh; }

private:
    int workflow = 0, tab_request = -1;
    tm_create_options creation{};
    tm_find_options finding{};
    tm_model* model = nullptr;
    bool owns_standalone_model = false;
    std::vector<ModelEntry> models;
    int active_model_idx = -1;
    bool show_multi_manager = false;
    int manager_selected_row = -1;
    std::vector<char> manager_row_selected;
    char batch_input_path[2048]{};

    std::vector<std::string> scene_folder_files;
    size_t scene_folder_index = 0;
    std::string scene_folder_dir;

    tm_results* results = nullptr;
    cv::Mat model_image;
    cv::Mat tpl, tpl_raw, scene, mask;
    bool show_save_roi_modal = false;
    char roi_save_path[2048]{};
    std::vector<tm_match> rows;
    std::vector<int> row_labels;
    std::vector<int> row_pool_indices;
    std::vector<std::vector<tm_detail>> details;
    std::vector<std::vector<tm_point>> contours;
    std::vector<std::vector<tm_point>> bounding_boxes;

    char template_path[2048]{}, scene_path[2048]{}, mask_path[2048]{};
    char model_path[2048]{}, output_path[2048]{}, csv_path[2048]{};
    std::string status;

    float roi_angle = 0.f;
    int roi_type = 0; // 0: 矩形, 1: 旋转矩形
    int roi_drag_mode = 0; // 0: 无, 1: 新建/角点拖拽, 2: 整体平移, 3: 旋转
    double roi_drag_start_mx = 0.0, roi_drag_start_my = 0.0;
    int roi_drag_start_rect[4]{0, 0, 100, 100};
    int roi[4]{0, 0, 100, 100};
    double roi_start_x = 0.0, roi_start_y = 0.0;

    int search_roi_drag_mode = 0;
    double search_roi_start_x = 0.0, search_roi_start_y = 0.0;

    bool roi_enabled = false, smooth = false, pixel_grid = true;
    bool model_from_template = false;
    int template_display = 1, preview_level = 0;
    bool show_template_features = false;
    bool mask_erase_mode = false, mask_restore_mode = false;
    bool mask_painting = false, pending_new_model = true;
    cv::Point mask_last_pt{-1, -1};
    int mask_brush_radius = 12;
    int display = 0, line_width = 1;
    bool show_bounding_box = true;
    bool show_min_envelope = true;
    bool show_overlap_box = true;
    bool show_features = true;
    bool show_cross_axes = false;
    bool show_match_index = true;
    bool show_match_score = true;
    bool overlay_judge = true;
    int display_preset = 0;
    int selected_match_row = -1;

    ImageViewport template_view, scene_view;
    cv::Mat preview_image;
    std::vector<tm_feature> features;
    unsigned int scene_texture = 0, template_texture = 0;

    bool load(const char* path, cv::Mat& image);
    std::string findMaskForTemplate(const std::string& tpl_file) const;
    void invalidateModel();
    void clearResults();
    void saveRoiImage();
    void resetRoiAngle();
    void clearRoi();
    void annotate();
    void upload(unsigned int& texture, const cv::Mat& image);
    void imageView(const char* title_en, const char* title_zh, unsigned int texture,
                   const cv::Mat& image, bool is_template_pane, ImageViewport& view);
    void drawMultiModelManager();
    void crop(cv::Mat& image, cv::Mat& cropped_mask);
    bool autoSettings();
    bool refreshFeatures();
    bool check(int result);
};
